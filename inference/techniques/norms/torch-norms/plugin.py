"""The norms slot's plain plugin: fused-norms' FP64 rows (rows.py) as the host form and its torch ops (torch_norms.py)
as the device form."""
from .norms import rows, torch_norms


class TorchNorms(rows.Rows):
    def exactness(self):
        """The level its rows keep (torch_norms.EXACTNESS): a row's bits its own at every row count, and a prompt
        row those of the same row decoded."""
        return dict(torch_norms.EXACTNESS)


for _name in (*torch_norms.OPERATIONS, *torch_norms.COMPOSED):
    setattr(TorchNorms, _name, staticmethod(getattr(torch_norms, _name)))


def create(context, options, parts):
    return TorchNorms()
