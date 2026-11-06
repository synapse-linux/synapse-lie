# SPDX-License-Identifier: MIT
"""Discriminating CPU ABI/descriptor controls; not candidate GPU evidence."""
import copy,importlib.util,json,sys,unittest
from pathlib import Path
Q=Path(__file__).resolve().parent;sys.path.insert(0,str(Q))
s=importlib.util.spec_from_file_location('audit',Q/'ssm-epilogue-vector-audit.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)


def fixture():
    native=json.loads((Q/'ssm_cu_mode/native-ABI-fixture.json').read_bytes())['native_metadata']
    candidate=copy.deepcopy(native)
    for role,row in candidate.items():
        name=row['.name'].replace('DenseF16SsmGrid4FixedKernel','DenseF16SsmEpilogueVectorKernel')
        name=name.replace('SsmConvBoundaryKernel','SsmEpilogueVectorBoundaryKernel')
        row['.name']=name;row['.symbol']=name+'.kd'
    return native,candidate


class Audit(unittest.TestCase):
    def test_only_candidate_projection_allocation_may_differ(self):
        native,candidate=fixture()
        m.validate_metadata(native,candidate,sentinel=True)
        candidate['projection']['.vgpr_count']-=1
        candidate['projection']['.sgpr_count']+=1
        m.validate_metadata(native,candidate,sentinel=False)
        with self.assertRaises(ValueError):m.validate_metadata(native,candidate,sentinel=True)
        candidate['boundary']['.vgpr_count']+=1
        with self.assertRaises(ValueError):m.validate_metadata(native,candidate,sentinel=False)

    def test_full_arguments_and_execution_fields_are_preserved(self):
        native,candidate=fixture()
        for role in native:
            for field,value in [('.wavefront_size',64),('.workgroup_processor_mode',0),
                ('.workgroup_processor_mode',True),('.kernarg_segment_size',44),
                ('.kernarg_segment_align',4),('.max_flat_workgroup_size',512),
                ('.uniform_work_group_size',True),('.uses_dynamic_stack',True),
                ('.private_segment_fixed_size',4),('.vgpr_spill_count',1),
                ('.sgpr_spill_count',False),('.group_segment_fixed_size',16384),
                ('.vgpr_count',257),('.sgpr_count',0)]:
                bad=copy.deepcopy(candidate);bad[role][field]=value
                with self.subTest(role=role,field=field),self.assertRaises(ValueError):
                    m.validate_metadata(native,bad,sentinel=False)
            for i,arg in enumerate(candidate[role]['.args']):
                for key in ('.offset','.size','.value_kind'):
                    bad=copy.deepcopy(candidate)
                    bad[role]['.args'][i][key]=(arg[key]+1 if isinstance(arg[key],int)else'bad')
                    with self.subTest(role=role,arg=i,key=key),self.assertRaises(ValueError):
                        m.validate_metadata(native,bad,sentinel=False)
        for role in native:
            bad=copy.deepcopy(candidate);del bad[role]
            with self.assertRaises(ValueError):m.validate_metadata(native,bad,sentinel=False)

    def test_every_nonallocation_nonentry_descriptor_bit_is_checked(self):
        # A synthetic descriptor exercises every bit of the comparison. Actual
        # descriptor-to-entry/ELF/metadata binding is a separate build check.
        raw=bytes(range(64));allowed=set(range(16*8,24*8))|set(range(48*8,48*8+10))
        refused=0
        for bit in range(512):
            bad=bytearray(raw);bad[bit//8]^=1<<(bit%8)
            if bit in allowed:m.descriptor_controls(raw,bytes(bad))
            else:
                with self.subTest(bit=bit),self.assertRaises(ValueError):
                    m.descriptor_controls(raw,bytes(bad))
                refused+=1
        self.assertEqual(refused,438)
        for bad in (raw[:-1],raw+b'\0'):
            with self.assertRaises(ValueError):m.descriptor_controls(raw,bad)


if __name__=='__main__':unittest.main()
