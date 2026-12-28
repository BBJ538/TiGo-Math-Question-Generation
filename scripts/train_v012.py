"""Isolated one-epoch training, reload and GGUF verification in separate processes."""
import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
if __name__=='__main__':
    if len(sys.argv)==1:
        for action in ('train','reload','export'):
            subprocess.run([sys.executable,'-B','-u','-X','utf8',__file__,action],cwd=ROOT,check=True)
        subprocess.run([sys.executable,'-B','-u','-X','utf8',str(ROOT/'scripts/generate_v010.py'),'v012'],cwd=ROOT,check=True)
    else:
        from verify_v005_qlora import run
        from generate_v010 import NEW,MODEL
        action=sys.argv[1]
        assert action in ['train','reload','export']
        run(action,1,dataset='hunan_v012',folder=NEW,adapter=MODEL.parent,manifest_path=ROOT/'data/v012/manifest.json')
