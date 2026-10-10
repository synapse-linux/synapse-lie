# SPDX-License-Identifier: MIT
"""Private diagnostic ABI only; checked against compiled C sizes/every offset."""
import ctypes as c


class Span(c.Structure):
    _fields_ = [('data', c.c_void_p), ('bytes', c.c_uint64)]


class Loan(c.Structure):
    _fields_ = [('address', c.c_uint64), ('bytes', c.c_uint64)]


class Segment(c.Structure):
    _fields_ = [('first', c.c_uint32), ('rows', c.c_uint32), ('pointers', Span), ('auxiliary', Span)]


class Tables(c.Structure):
    _fields_ = [(p, c.c_uint32) for p in ('abi_version', 'struct_bytes', 'streams', 'layers',
        'pointer_fields', 'auxiliary_fields', 'pointer_alignment')] + [('segments', Span)]


class Info(c.Structure):
    _fields_ = [(p, c.c_uint32) for p in ('rows', 'streams', 'layers', 'pointer_fields',
        'auxiliary_fields', 'max_rows', 'max_end', 'pointer_alignment')] + [
        (p, c.c_uint64) for p in ('i32_bytes', 'i64_bytes', 'auxiliary_bytes', 'positions', 'stream_ids', 'first', 'counts')]


class Prep(c.Structure):
    _fields_ = [(p, c.c_uint32) for p in ('abi_version', 'struct_bytes', 'rows', 'capacity', 'context', 'bits',
        'rope_mode', 'section_h', 'section_w')] + [('epsilon', c.c_float), ('stream', c.c_void_p)] + [
        (p, Span) for p in ('position', 'projected', 'q_scale', 'k_scale', 'i_scale', 'inv_freq', 'rope', 'delta',
                          'q', 'k', 'v', 'k_scales', 'v_scales', 'iq', 'index_keys', 'status')]


class Score(c.Structure):
    _fields_ = [(p, c.c_uint32) for p in ('abi_version', 'struct_bytes', 'rows', 'capacity', 'context', 'budget',
        'rope_mode', 'section_h', 'section_w')] + [('epsilon', c.c_float), ('stream', c.c_void_p)] + [
        (p, Span) for p in ('position', 'keys', 'pooled', 'queries', 'scale', 'inv_freq', 'rope', 'delta',
                          'scores', 'pool_status', 'row_status')]


class Select(c.Structure):
    _fields_ = [(p, c.c_uint32) for p in ('abi_version', 'struct_bytes', 'rows', 'capacity', 'context', 'budget', 'ratio')
              ] + [('stream', c.c_void_p)] + [(p, Span) for p in ('position', 'scores', 'ids', 'counts', 'sparse', 'status')]


class Attention(c.Structure):
    _fields_ = [(p, c.c_uint32) for p in ('abi_version', 'struct_bytes', 'rows', 'capacity', 'context', 'bits')
              ] + [('stream', c.c_void_p)] + [(p, Span) for p in ('position', 'q', 'k', 'v', 'k_scales', 'v_scales',
                  'ids', 'counts', 'sparse', 'prep_status', 'selection_status', 'partial_o', 'partial_m', 'partial_l',
                  'out', 'plan_status', 'chunk_status', 'status')]


class Multi(c.Structure):
    _fields_ = [(p, c.c_uint32) for p in ('abi_version', 'struct_bytes', 'layer')] + [('tables', Tables),
        ('device_ints', Span), ('device_pointers', Span), ('positions', Span), ('prep', Prep), ('index', Score),
        ('selection', Select), ('attention', Attention)]

class Node(c.Structure):
    _fields_ = [('kind', c.c_uint32), ('name', c.c_char*256)] + [(p,c.c_uint32) for p in (
        'grid_x', 'grid_y', 'grid_z', 'block_x', 'block_y', 'block_z', 'dynamic_shared_bytes')]

class Trace(c.Structure):
    _fields_ = [('count', c.c_uint32), ('nodes', Node*64)]

CLASSES = [Span, Loan, Segment, Tables, Info, Prep, Score, Select, Attention, Multi, Node, Trace]
C_TYPES = ['lie_cuda_span', 'lie_row_pointer_loan', 'lie_row_tables_segment', 'lie_row_tables_args',
           'lie_row_tables_info', 'lie_cuda_attn_prep_args', 'lie_cuda_qsa_score_args',
           'lie_cuda_qsa_select_args', 'lie_cuda_attention_args', 'lie_cuda_attn_multi_args', 'lie_test_multi_node', 'lie_test_multi_trace']


def bind(path):
    lib = c.CDLL(str(path)); lib.lie_test_attn_multi_abi.argtypes = [c.c_uint32, c.c_uint32]
    lib.lie_test_attn_multi_abi.restype = c.c_uint64
    for i, cls in enumerate(CLASSES):
        if lib.lie_test_attn_multi_abi(i, 0) != c.sizeof(cls) or lib.lie_test_attn_multi_abi(i, 0xffffffff) != len(cls._fields_):
            raise RuntimeError('Compiled C size/field inventory differs: '+cls.__name__)
        for j, (name, _) in enumerate(cls._fields_, 1):
            if lib.lie_test_attn_multi_abi(i, j) != getattr(cls, name).offset:
                raise RuntimeError('Compiled C field offset differs: '+cls.__name__+'.'+name)
    for name in ('lie_cuda_attn_multi_validate', 'lie_cuda_attn_multi_enqueue'):
        fn = getattr(lib, name); fn.argtypes = [c.POINTER(Multi), c.c_void_p]; fn.restype = c.c_int
    for name in ('lie_cuda_attn_multi_guard_validate', 'lie_cuda_attn_multi_guard_enqueue'):
        fn = getattr(lib, name); fn.argtypes = [c.POINTER(Multi), Span, c.c_void_p]; fn.restype = c.c_int
    lib.lie_row_tables_layout.argtypes = [c.POINTER(Tables), c.POINTER(Info), c.c_void_p]
    lib.lie_row_tables_layout.restype = c.c_int
    lib.lie_row_tables_pack.argtypes = [c.POINTER(Tables), Span, Span, Span, c.POINTER(Info), c.c_void_p]
    lib.lie_row_tables_pack.restype = c.c_int
    lib.lie_test_multi_capture_begin.argtypes = [c.c_void_p]; lib.lie_test_multi_capture_begin.restype = c.c_int
    lib.lie_test_multi_capture_end.argtypes = [c.c_void_p, c.POINTER(Trace), c.c_void_p]; lib.lie_test_multi_capture_end.restype = c.c_int
    return lib
