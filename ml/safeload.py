"""Read a legacy torch checkpoint with an allow-list unpickler: nothing but tensors can be built."""
import collections, pickle, struct
import numpy as np
import torch

DTYPES = {'FloatStorage': ('<f4', torch.float32), 'LongStorage': ('<i8', torch.int64)}

class _Storage:
    def __init__(self, name):
        self.name = name

def _tensor(storage, offset, size, stride, *_):
    return (storage, offset, size, stride)

class _Safe(pickle.Unpickler):
    storages = None
    def find_class(self, module, name):
        if (module, name) == ('collections', 'OrderedDict'):
            return collections.OrderedDict
        if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
            return _tensor
        if module == 'torch' and name in DTYPES:
            return _Storage(name)
        raise pickle.UnpicklingError(f'refused {module}.{name}')
    def persistent_load(self, pid):
        kind, storage_type, key, _location, count, *_ = pid
        assert kind == 'storage'
        self.storages[key] = (storage_type.name, count)
        return key

def load_state_dict(path):
    with open(path, 'rb') as f:
        for _ in range(3):  # magic number, protocol version, system info
            _Safe(f).load()
        u = _Safe(f)
        u.storages = {}
        tree = u.load()
        keys = _Safe(f).load()
        data = {}
        for key in keys:
            kind, count = u.storages[key]
            (n,) = struct.unpack('<q', f.read(8))
            assert n == count
            data[key] = np.frombuffer(f.read(n * np.dtype(DTYPES[kind][0]).itemsize), DTYPES[kind][0]).copy()
    out = collections.OrderedDict()
    for name, (key, offset, size, stride) in tree.items():
        t = torch.from_numpy(data[key])
        out[name] = t.as_strided(size, stride, offset).clone()
    return out
