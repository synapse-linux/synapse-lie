# SPDX-License-Identifier: MIT
"""Qualified scalar data-review math only; no model forward or GPU access."""
import array,math

def require(value,message):
 if not value:raise RuntimeError(message)

def difference(left,right):
 require(len(left)==len(right),'Compared row shape differs')
 delta=[float(a)-float(b)for a,b in zip(left,right)]
 mean=math.fsum(delta)/len(delta)
 lb=array.array('I');lb.frombytes(left.tobytes());rb=array.array('I');rb.frombytes(right.tobytes())
 return dict(different_F32_elements=sum(a!=b for a,b in zip(lb,rb)),max_abs=max(abs(x)for x in delta),RMS=math.sqrt(math.fsum(x*x for x in delta)/len(delta)),mean_offset=mean,centered_RMS=math.sqrt(math.fsum((x-mean)**2 for x in delta)/len(delta)))

def terminal(row,token):
 maximum=max(row);mass=math.fsum(math.exp(float(x)-maximum)for x in row)
 return dict(raw_terminal_rank=1+sum(x>row[token]for x in row),raw_terminal_margin_to_next=float(row[token])-max(x for i,x in enumerate(row)if i!=token),raw_full_softmax_terminal_probability=math.exp(float(row[token])-maximum)/mass)
