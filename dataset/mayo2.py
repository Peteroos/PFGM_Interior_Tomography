import torch
import math
import os
import glob

import numpy as np
import torch.distributed as dist
from torch.utils.data import Dataset
from torchvision import transforms
from torch.utils.data.sampler import Sampler

from .augment import AugmentPipe

class MayoDataset(Dataset):
    def __init__(self, root, split='train', **augment_kwargs):
        self.path = os.path.join(root, split)
        self.list = np.array(sorted(glob.glob(os.path.join(self.path, '*.npz'))))
        self.data_len = len(self.list)
        self.augment = AugmentPipe(**augment_kwargs)
        self.split = split
        
    def __getitem__(self, index):
        data_path = self.list[index]
        data = np.load(data_path)
        ndct = data['ndct']
        ldct = data['ldct']
        ndct = ndct.astype(np.float32)
        ldct = ldct.astype(np.float32)
        ndct = torch.from_numpy(ndct) / 2000.
        ldct = torch.from_numpy(ldct) / 2000.

        if self.split == 'train':
            ndct = ndct[None, None, ...]
            ldct = ldct[None, None, ...]
            ndct, ldct = self.augment(ndct, ldct)
            ndct = ndct.squeeze(0)
            ldct = ldct.squeeze(0)

        ndct = ndct * 2 - 1
        ldct = ldct * 2 - 1
        ndct.clamp_(-1., 1.)
        ldct.clamp_(-1., 1.)

        if self.split == "train":
            return ndct, ldct
        
        path = data_path.split('/')[-1].split('.')[0] + ".npy"
        if self.split == "test":
            return ldct, path

    def __len__(self):
        return self.data_len
    
class GeneralDistributedSampler(Sampler):
    """Sampler that restricts data loading to a subset of the dataset.

    It is especially useful in conjunction with
    :class:`torch.nn.parallel.DistributedDataParallel`. In such case, each
    process can pass a DistributedSampler instance as a DataLoader sampler,
    and load a subset of the original dataset that is exclusive to it.

    .. note::
        Dataset is assumed to be of constant size.

    Arguments:
        dataset: Dataset used for sampling.
        num_replicas (optional): Number of processes participating in
            distributed training.
        rank (optional): Rank of the current process within num_replicas.
        pad: pad data by replicating samples
    """

    def __init__(self, dataset, num_replicas=None, rank=None, pad=False):
        if num_replicas is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = dist.get_world_size()
        if rank is None:
            if not dist.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = dist.get_rank()
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.pad = pad
        self.epoch = 0
        if self.pad:
            self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
            self.total_size = self.num_samples * self.num_replicas
        else:
            self.num_samples = int(math.ceil((len(self.dataset)-self.rank) * 1.0 / self.num_replicas))
            self.total_size = len(self.dataset)

    def __iter__(self):
        # deterministically shuffle based on epoch
        g = torch.Generator()
        g.manual_seed(self.epoch)
        indices = torch.randperm(len(self.dataset), generator=g).tolist()

        # add extra samples to make it evenly divisible
        if self.pad:
            indices += indices[:(self.total_size - len(indices))]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch

if __name__ == "__main__":
    dataset = MayoDataset("/gpfs/u/scratch/DTIR/DTIRxnjn/data/mayo/fullImage/3mm", split="test")
    loader = torch.utils.data.DataLoader(dataset, batch_size=1)
    # for i, (ndct, ldct) in enumerate(loader):
    #     print(i, ndct.shape, ldct["x_cond"].shape)
    for i, (ldct, path) in enumerate(loader):
        print(i, ldct.shape, path)