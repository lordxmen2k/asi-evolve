from pathlib import Path
from asi_evolve._vendor.ASI_Evolve.cognition import Cognition
from asi_evolve._vendor.ASI_Evolve.utils.structures import CognitionItem

def init_cognition(storage_dir: str):
    cog = Cognition(storage_dir=storage_dir)
    cog.add(CognitionItem(
        content='No prior domain knowledge provided.',
        source='user'
    ))
    cog._save()
    return cog

if __name__ == '__main__':
    cog = init_cognition('./cognition_data')
    print(f'Loaded {len(cog)} cognition items')
