# SPDX-License-Identifier: MIT
# Exact bounded extraction functions from the original R792 collector.
from pathlib import Path,PurePosixPath
import tarfile

def validate_member(member,label,seen,total,limits):
    path=PurePosixPath(member.name)
    if (path.is_absolute()or not path.parts or path.parts[0]!=label or '..'in path.parts or
        member.name in seen or not(member.isfile()or member.isdir())or member.size<0 or
        member.size>limits['per_file_bytes']or total+member.size>limits['uncompressed_bytes']):
        raise ValueError('Unsafe or oversized Mini evidence member: '+member.name)
    if member.isdir()and member.size:raise ValueError('Nonempty directory member')
    if len(path.parts)==1 and not member.isdir():raise ValueError('Evidence root must be a directory')
    seen.add(member.name)
    return path,total+member.size

def extract_archive(input_stream,base,label,limits):
    assert not(base/label).exists(),'Refuse to overwrite collected evidence'
    total=0;seen=set()
    with tarfile.open(fileobj=input_stream,mode='r|')as stream:
        for member in stream:
            path,total=validate_member(member,label,seen,total,limits)
            target=base/Path(*path.parts)
            if member.isdir():target.mkdir(parents=True,exist_ok=True);continue
            target.parent.mkdir(parents=True,exist_ok=True)
            data=stream.extractfile(member);assert data is not None
            with target.open('xb')as output:
                remaining=member.size
                while remaining:
                    block=data.read(min(remaining,1024**2));assert block,'Truncated evidence file'
                    output.write(block);remaining-=len(block)
    return dict(headers=len(seen),file_bytes=total)
