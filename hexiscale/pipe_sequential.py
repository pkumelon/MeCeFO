import torch.nn as nn 
from typing import Tuple

class PipeSequential(nn.Sequential):
    """
    Pipe variant of ``nn.Sequential`` which supports multiple inputs.
    """

    def forward(self, *inputs, pp_fail_flag=False,current_iter=None):
        # print(self,current_iter,flush=True) 
        for module in self:
            if isinstance(inputs, Tuple):  # type: ignore[arg-type]
                inputs = module(*inputs, pp_fail_flag=pp_fail_flag,current_iter=current_iter)
            else:
                # Don't expand single variables (ex: lists/Tensor)
                inputs = module(inputs, pp_fail_flag=pp_fail_flag,current_iter=current_iter)
        return inputs