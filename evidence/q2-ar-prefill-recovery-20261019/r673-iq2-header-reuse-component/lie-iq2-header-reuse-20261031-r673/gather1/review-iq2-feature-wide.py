# SPDX-License-Identifier: MIT
"""Complete original numerical oracle plus independently checked actual graph."""
import hashlib
import importlib.util
import json
from pathlib import Path

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value

HERE=Path(__file__).resolve().parent
mixed=module('mixed_iq2_numerics',HERE/'review-iq2-real-route.py')
oracle=module('original_iq2_fp64',HERE/'review-iq2-halfwave.py')
require=mixed.require

def comparison_protocol(control_features,same_feature_variant):
    require(type(control_features)is int and control_features in(64,128),'Unknown control features')
    require(type(same_feature_variant)is str and
        same_feature_variant in ('wave-output','half-stage','weight-global32','weight-buffer32','header-reuse'),'Unknown same-feature variant')
    if control_features==64:
        require(same_feature_variant=='wave-output','Variant requires same-feature control')
        return 'synapse-lie.iq2-feature-wide-mixed.v1','iq2-feature-wide-real-graph-v1'
    require(type(control_features)is int and control_features==128,'Unknown control features')
    return (f'synapse-lie.iq2-feature-{same_feature_variant}-mixed.v1',
            f'iq2-feature-{same_feature_variant}-real-graph-v1')

def graph_contract(logs,routes,symbols,width,*,control_features=64,same_feature_variant='wave-output'):
    require(type(width)is int and width in(64,128),'Unknown candidate token width')
    require(type(control_features)is int and control_features in(64,128) and
        (control_features==64 or width==128),'Unknown control feature geometry')
    require(set(symbols)=={'native64','native128','candidate'} and
        len(set(symbols.values()))==3,'Ambiguous reached symbols')
    binding=[row for row in logs if 'binding' in row]
    _,binding_name=comparison_protocol(control_features,same_feature_variant)
    expected_binding=dict(binding=binding_name,nodes=192,
        candidate_tile_rows=width,native64=symbols['native64'],native128=symbols['native128'],
        candidate=symbols['candidate'],threads=256,explicit_arguments=2304,edges=191)
    if control_features==128:
        expected_binding.update(control_features=128,candidate_features=128)
        require(len(binding)==1 and all(type(binding[0].get(k))is int for k in
            ['nodes','candidate_tile_rows','control_features','candidate_features',
             'threads','explicit_arguments','edges']),'Wrong wave-output binding integer type')
    require(binding==[expected_binding],
        'Wrong actual graph binding')
    banks=[row for row in logs if 'graph_bank' in row]
    nodes=[row for row in logs if 'graph_node' in row]
    edges=[row for row in logs if 'graph_edge' in row]
    require(len(banks)==48 and len(nodes)==192 and len(edges)==191,'Incomplete actual graph')
    allocated=[];by_id={};shared_input=None
    for ordinal,(bank,route) in enumerate(zip(banks,routes),1):
        require(set(bank)=={'graph_bank','weights','up','input','tiles','bounds',
            'rows_in','rows_out','native_output','candidate_output','map_tiles',
            'pair_offset','wide_tiles','tail_tiles','padded_rows'},'Unknown bank fields')
        require(all(type(v)is int for v in bank.values()),'Invalid bank integer type')
        state=route['state'];padded=sum((n+15)//16*16 for n in route['counts'])
        require(bank['graph_bank']==ordinal and bank['map_tiles']==route['map_tiles'] and
            bank['pair_offset']==state['pair_offset'] and bank['wide_tiles']==state['pair_tiles'] and
            bank['tail_tiles']==state['tail_tiles'] and bank['padded_rows']==padded,'Actual map scope differs')
        by_id[ordinal]=bank
        if shared_input is None:shared_input=bank['input']
        require(bank['input']==shared_input,'Changed shared activation bank')
        sizes=dict(weights=512*640*660,up=512*640*660,input=2048*2560*2,
            tiles=bank['map_tiles']*4,bounds=513*4,rows_in=padded*4,rows_out=padded*4,
            native_output=20480*640*4,candidate_output=20480*640*4)
        for name,size in sizes.items():
            address=bank[name];alignment=2 if name in('weights','up','input')else 4
            require(0<address<2**64-size and address%alignment==0,'Invalid device span')
            if name=='input' and ordinal>1:continue
            require(all(address+size<=p or p+n<=address for p,n in allocated),'Borrowed bank aliases')
            allocated.append((address,size))
    for index,node in enumerate(nodes):
        require(set(node)=={'graph_node','ordinal','arm','tile_rows','candidate','symbol',
            'grid','block','dynamic_lds','arguments'},'Unknown node fields')
        arm=index//96;ordinal=(index%96)//2+1;wide=index%2==0
        tile_rows=128 if wide else 64;changed=bool(arm and tile_rows==width)
        require(type(node['graph_node'])is int and node['graph_node']==index and
            type(node['ordinal'])is int and node['ordinal']==ordinal and
            type(node['arm'])is int and node['arm']==arm and
            type(node['tile_rows'])is int and node['tile_rows']==tile_rows and
            node['candidate']is changed,'Wrong actual node identity')
        bank=by_id[ordinal]
        require(node['symbol']==symbols['candidate'if changed else'native128'if wide else'native64'],
            'Wrong reached numerical symbol')
        require(all(isinstance(node[k],list) and len(node[k])==3 and
            all(type(v)is int for v in node[k])for k in('grid','block')) and
            node['grid']==[5 if changed or (wide and control_features==128) else 10,
                bank['wide_tiles'if wide else'tail_tiles'],1] and
            node['block']==[256,1,1] and type(node['dynamic_lds'])is int and node['dynamic_lds']==0,
            'Wrong actual graph geometry')
        tile=bank['tiles']+4*(bank['pair_offset']+(0 if wide else bank['wide_tiles']))
        expected=[bank['weights'],bank['input'],tile,bank['bounds'],bank['rows_in'],bank['rows_out'],
            0,bank['candidate_output'if arm else'native_output'],0,640,2560,bank['up']]
        require(isinstance(node['arguments'],list) and len(node['arguments'])==12 and
            all(type(v)is int for v in node['arguments']) and node['arguments']==expected,
            'Actual borrowed argument differs')
    require(all(set(e)=={'graph_edge','to'} and all(type(v)is int for v in e.values())for e in edges) and
        edges==[dict(graph_edge=i,to=i+1)for i in range(191)],'Wrong actual dependencies')
    result=dict(graphs=1,nodes=192,explicit_arguments=2304,edges=191,
        candidate_tile_rows=width,native_output_features_per_CTA=control_features,
        candidate_output_features_per_CTA=128,threads=256,all_borrowed_spans_disjoint=True)
    if control_features==128:
        del result['native_output_features_per_CTA']
        result.update(native_wide_output_features_per_CTA=128,
            native_tail_output_features_per_CTA=64)
    return result

def metadata(logs,routes,source_sha,symbols,width,*,control_features=64,gather=0,same_feature_variant='wave-output'):
    require(type(gather)is int and gather in(0,1),'Unknown numerical gather mode')
    mixed.route_metadata(logs,routes,source_sha,gather)
    cases=mixed.case_metadata(logs)
    graph=graph_contract(logs,routes,symbols,width,control_features=control_features,
        same_feature_variant=same_feature_variant)
    require([x for x in logs if 'device_binding_refusals'in x]==[dict(device_binding_refusals=21,output_unchanged=True)],'Missing actual binding refusals')
    require(len(logs)==926,'Unknown or missing diagnostic records')
    return cases,graph

def loaded(root,plan):
    image=root/'loaded-images';report=json.loads((image/'loaded-codeobjects.json').read_text())
    require(report['passed']is True and report['memory_objects_observed']>=1 and
        len(report['targets'])==3,'Missing loaded image roles')
    require({v['name']for v in report['targets']}=={'parent','candidate','carry'},'Unexpected image roles')
    require(set(plan['loaded_images'])=={'parent','candidate','carry'},'Wrong frozen image roles')
    result={}
    for role in('parent','candidate','carry'):
        expected=(image/('expected-'+role+'.hsaco')).read_bytes()
        actual=(image/('loaded-'+role+'-storage.hsaco')).read_bytes();want=plan['loaded_images'][role]
        require(len(expected)==want['bytes'] and hashlib.sha256(expected).hexdigest()==want['sha256'],
            'Expected complete image differs')
        require(expected==actual,'Actual complete image differs')
        result[role]=dict(sha256=want['sha256'],bytes=len(actual))
    return result

def check(root,want,*,control_features=64,gather=0,same_feature_variant='wave-output'):
    root=Path(root);raw=(root/'plan.json').read_bytes()
    require(hashlib.sha256(raw).hexdigest()==want,'Frozen plan digest differs')
    plan=json.loads(raw)
    require(type(control_features)is int and control_features in(64,128),
        'Unknown numerical comparison')
    schema,_=comparison_protocol(control_features,same_feature_variant)
    require(plan['schema']==schema and
        plan['model_inference']is False,'Wrong frozen numerical scope')
    if control_features==128:
        require(all(type(plan[k])is int and plan[k]==128 for k in
            ['control_features','candidate_features','candidate_tile_rows']),
            'Wrong wide output comparison')
    for name,digest in plan['staged_sha256'].items():
        with (root/name).open('rb')as f:require(hashlib.file_digest(f,'sha256').hexdigest()==digest,name)
    require(json.loads((root/'fixture-exit.json').read_text())['actual_exit_code']==0,'Fixture failed')
    data=json.loads((root/'real-routes.json').read_text());routes=data['routes']
    require(len(routes)==48 and hashlib.sha256((root/'real-routes.json').read_bytes()).hexdigest()==
        plan['real_route_data_sha256'],'Captured route source differs')
    route_reader=module('original_real_route_check',root/'route-review.py')
    for index,route in enumerate(routes,1):route_reader.check_record(route,index)
    logs=[json.loads(line)for line in(root/'fixture.jsonl').read_text().splitlines()]
    cases,graph=metadata(logs,routes,plan['real_route_data_sha256'],plan['symbols'],
        plan['candidate_tile_rows'],control_features=control_features,gather=gather,
        same_feature_variant=same_feature_variant)
    grid=json.loads((root/'oracle-grid.json').read_text())
    require(len(grid)==256 and all(type(x)is int and 0<=x<2**64 and
        all((x>>(8*j))&255 in(8,25,43)for j in range(8))for x in grid),'Wrong original IQ2 grid')
    numerical=mixed.arrays(root/'arrays.bin.gz',root/'arrays.bin.gz.witness.jsonl',cases,grid,oracle)
    for index,ordinal in enumerate((1,24,48),48):
        require(numerical['arrays'][index]['sha256']!=numerical['arrays'][ordinal-1]['sha256'],
            'Changed activation output stayed stale')
    images=loaded(root,plan)
    return dict(passed=True,numerics=numerical,graph_contract=graph,loaded_codeobjects=images,
        timing=mixed.timings(logs),changed_graph_inputs_independently_checked=True,
        model_inference=False,quality_assessed=False,normal_default_changed=False)

if __name__=='__main__':
    import sys,traceback
    root=Path(sys.argv[1]);want=sys.argv[2];out=dict(passed=False,plan_sha256=want)
    try:out.update(check(root,want),passed=True)
    except BaseException as error:out.update(error=repr(error),traceback=traceback.format_exc())
    (root/'independent-review.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps({k:v for k,v in out.items()if k not in('numerics','timing')}))
    raise SystemExit(0 if out['passed']else 1)
