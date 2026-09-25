"""Auto-generated init_cognition.py — wraps a text file as a single cognition item."""
from pathlib import Path
from asi_evolve._vendor.ASI_Evolve.cognition import Cognition
from asi_evolve._vendor.ASI_Evolve.utils.structures import CognitionItem

_CURRICULUM = Path('/run/csi/mount-root/nas/eab0d61a99b6696edb3d2aff87b585e8/asi-evolve/.pytest-tmp/test_cognition_can_be_a_text_f0/paper.md').read_text(encoding='utf-8')

def init_cognition(storage_dir: str):
    cog = Cognition(storage_dir=storage_dir)
    cog.add(CognitionItem(content=_CURRICULUM[:8000], source='curriculum'))
    cog._save()
    return cog

if __name__ == '__main__':
    cog = init_cognition('./cognition_data')
    print(f'Loaded {len(cog)} cognition items')
