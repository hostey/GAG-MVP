"""Install one sidebar entry for GAGS Venture Intelligence, preserving page scripts."""
from pathlib import Path
import argparse, shutil, datetime

PREFIXES = ('03_Venture_Intelligence.py','04_VIC_Market_Evidence.py','05_VIC_Assumption_Validation.py','06_VIC_Competitive_Intelligence.py','07_VIC_Integrated_Intelligence.py','07_Venture_Profile_Intelligence.py','08_VIC_Hardware_Financial.py','09_VIC_Hardware_Integrated.py')

def install(root: Path):
    pages = root / 'pages'
    if not pages.is_dir(): raise ValueError(f'No Streamlit pages directory: {pages}')
    dest = root / 'gags_vic' / 'ui_pages'
    dest.mkdir(parents=True, exist_ok=True)
    found = []
    for name in PREFIXES:
        source = pages / name
        target = dest / name
        if source.exists():
            if target.exists(): raise ValueError(f'Conflict: both {source} and {target} exist; resolve manually')
            shutil.move(str(source), str(target))
            found.append(name)
        elif target.exists(): found.append(name)
    if not found: raise ValueError('No VIC pages found. Install VIC modules first.')
    hub_source = Path(__file__).with_name('02_Venture_Intelligence_Hub.py')
    hub_target = pages / hub_source.name
    if hub_target.exists() and hub_target.read_bytes() != hub_source.read_bytes():
        backup = pages / (hub_target.stem + '.backup_' + datetime.datetime.now().strftime('%Y%m%d_%H%M%S') + '.txt')
        shutil.copy2(hub_target, backup)
    shutil.copy2(hub_source, hub_target)
    print(f'Installed one Venture Intelligence sidebar entry; {len(found)} internal pages available.')
    print('Internal pages:', ', '.join(found))
    print('Database and scientific pages were not modified.')

if __name__ == '__main__':
    p = argparse.ArgumentParser();p.add_argument('--project-root', default='.', type=Path)
    a=p.parse_args();install(a.project_root.resolve())
