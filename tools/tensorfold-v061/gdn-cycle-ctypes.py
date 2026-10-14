# SPDX-License-Identifier: MIT
"""Private C ABI declarations for GPU qualification, never a production client."""
import ctypes as c


class Span(c.Structure):
    _fields_ = [('data', c.c_void_p), ('bytes', c.c_uint64)]


class Options(c.Structure):
    _fields_ = [(x, c.c_uint32) for x in ('max_streams', 'max_rows', 'layers')] + [('memory_budget_bytes', c.c_size_t)]


class Ticket(c.Structure):
    _fields_ = [('owner', c.c_void_p), ('generation', c.c_uint64)]


class Input(c.Structure):
    _fields_ = [('id', c.c_uint64), ('rows', c.c_uint32)]


class State(c.Structure):
    _fields_ = [('id', c.c_uint64), ('convolution', Span), ('recurrent', Span)]


class Status(c.Structure):
    _fields_ = [('phase', c.c_int), ('generation', c.c_uint64), ('accepted_rounds', c.c_uint64)] + [
        (x, c.c_uint32) for x in ('registered_streams', 'pending_streams', 'streams', 'rows',
                                'layers_attempted', 'current_parity', 'cancelled', 'holds')] + [('storage_bytes', c.c_size_t)]


class Sizes(c.Structure):
    _fields_ = [(x, c.c_uint64) for x in ('device_bytes', 'pinned_bytes', 'metadata_bytes')]


class Layout(c.Structure):
    # Internal metadata only, audited against the exact compiled C17 planner.
    _fields_ = [('sizes', Sizes)] + [(x, c.c_uint64) for x in (
        'q', 'k', 'v', 'g', 'beta', 'projection', 'y', 'out', 'xs', 'integers', 'pointers',
        'key_bytes', 'value_bytes', 'gate_bytes', 'projection_bytes', 'i32_bytes', 'i64_bytes', 'commit_counts')]


class Launch(c.Structure):
    _fields_ = [('abi_version', c.c_uint32), ('struct_bytes', c.c_uint32), ('device', c.c_int32)] + [
        (x, c.c_uint32) for x in ('grid_x', 'grid_y', 'grid_z', 'shared_bytes')]


class IO(c.Structure):
    _fields_ = [(x, c.c_uint32) for x in ('abi_version', 'struct_bytes', 'kind', 'rows', 'streams', 'nk', 'nv')] + [
        ('epsilon', c.c_float), ('launch', Launch), ('stream', c.c_void_p), ('buffers', Span * 16), ('conv_loans', Span)]


class Tree(c.Structure):
    _fields_ = [(x, c.c_uint32) for x in ('abi_version', 'struct_bytes', 'nodes', 'streams', 'max_rows', 'slots',
        'hk', 'hv', 'dv', 'key_type', 'table_mode', 'save_final', 'pending_nodes', 'pending_width',
        'pending_row_stride', 'pending_count_stride')] + [('launch', Launch), ('stream', c.c_void_p),
        ('buffers', Span * 18), ('state_loans', Span), ('final_loans', Span)]


class Round(c.Structure):
    _fields_ = [('abi_version', c.c_uint32), ('struct_bytes', c.c_uint32), ('front', IO), ('tree', Tree), ('back', IO)]


class Weights(c.Structure):
    _fields_ = [(x, Span) for x in ('conv_w', 'a_log', 'dt_bias', 'norm_w')] + [('epsilon', c.c_float)]


class Commit(c.Structure):
    _fields_ = [(x, Span) for x in ('counts', 'projection', 'convolution', 'starts')] + [
        (x, c.c_uint32) for x in ('streams', 'layers', 'rows', 'max_rows', 'nk', 'nv')]


class Error(c.Structure):
    _fields_ = [('message', c.c_char * 256)]


def schema():
    return {name: {'size': c.sizeof(cls), 'align': c.alignment(cls),
                   'offsets': {field: getattr(cls, field).offset for field, _ in cls._fields_}}
            for name, cls in globals().items() if isinstance(cls, type) and issubclass(cls, c.Structure)}


def bind(path):
    lib = c.CDLL(str(path))
    p, err = c.c_void_p, c.POINTER(Error)
    signatures = {
        'lie_pending_rows_create': [c.POINTER(Options), c.POINTER(p), err],
        'lie_pending_rows_add': [p, c.c_uint64, err],
        'lie_pending_rows_begin': [p, c.POINTER(Input), c.c_uint32, c.POINTER(Ticket), err],
        'lie_pending_rows_snapshot': [p, c.POINTER(Status), err],
        'lie_pending_rows_cancel': [p, Ticket, err],
        'lie_pending_rows_close': [c.POINTER(p), err],
        'lie_cuda_gdn_cycle_plan': [c.POINTER(Options), c.c_uint32, c.c_uint32, c.POINTER(Sizes), err],
        'lie_cuda_gdn_cycle_layout_plan': [c.POINTER(Options), c.c_uint32, c.c_uint32, c.POINTER(Layout), err],
        'lie_cuda_gdn_cycle_create': [p, c.c_uint32, c.c_uint32, Span, p, c.c_uint64, c.c_uint64, c.POINTER(p), err],
        'lie_cuda_gdn_cycle_begin': [p, Ticket, Span, err],
        'lie_cuda_gdn_cycle_layer': [p, Ticket, c.c_uint32, c.POINTER(Weights), c.POINTER(Round), err],
        'lie_cuda_gdn_cycle_enqueue': [p, Ticket, c.c_uint32, c.POINTER(Round), Span, err],
        'lie_cuda_gdn_cycle_seal': [p, Ticket, Span, c.c_uint32, err],
        'lie_cuda_gdn_cycle_poll': [p, Ticket, c.POINTER(c.c_uint32), err],
        'lie_cuda_gdn_cycle_accept_begin': [p, Ticket, c.POINTER(c.c_int32), c.c_uint32, c.POINTER(Commit), err],
        'lie_cuda_gdn_cycle_accept_convolution': [p, Ticket, err],
        'lie_cuda_gdn_cycle_accept_seal': [p, Ticket, Span, err],
        'lie_cuda_gdn_cycle_accept_poll': [p, Ticket, c.POINTER(c.c_uint32), err],
        'lie_cuda_gdn_cycle_discard': [p, Ticket, err],
        'lie_cuda_gdn_cycle_close': [c.POINTER(p), err],
    }
    for name, args in signatures.items():
        function = getattr(lib, name)
        function.argtypes, function.restype = args, c.c_int
    return lib
