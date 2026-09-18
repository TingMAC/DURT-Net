# Third-party notices

- `models/modules/DCNv2/` retains its source and original BSD 3-Clause license, copyright 2019 Charles Shang. The supplied `setup.py` identifies `https://github.com/charlesshang/DCNv2` as its upstream. The historical project README additionally acknowledged another DCNv2 fork; no particular upstream commit has been established during packaging.
- `utils/util.py` retains its source notice identifying EDVR's utilities as its basis (`https://github.com/xinntao/EDVR`). The original project also acknowledged BasicSR and LOUPE. Retained training, scheduling, and utility files originate from the supplied research tree; a complete upstream commit history was not supplied.
- PyTorch and torchvision are external dependencies. The architecture loads torchvision's pretrained VGG19; weights are not redistributed here.

The original repository-wide README concerned a different method and has been replaced. Existing source notices and the bundled DCNv2 license are preserved. No blanket relicensing of third-party code is asserted. Authors should resolve any missing upstream license notices before describing the complete project as licensed under a new project-wide license.
