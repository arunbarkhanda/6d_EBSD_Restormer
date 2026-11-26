import subprocess
from shutil import move
import numpy as np
import platform
import os

def gen_data(datadir: str, num_files: int, pipeline: str, 
        output_file: str, path_to_dream3d: str='./',
        start_num: int=1, as_numpy: bool=True):
    
    if platform.system() == 'Windows':
        startupinfo = subprocess.STARTUPINFO()
        startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startupinfo.wShowWindow = subprocess.SW_HIDE
    else:
        startupinfo = None
        
    if datadir[-1] != '/':
        datadir = datadir+'/'
    if path_to_dream3d[-1] != '/':
        path_to_dream3d = path_to_dream3d+'/'
        
    for i in range(start_num, num_files+start_num):

        out_path = datadir + ('test_generation{}.npy'.format(i) if as_numpy else '{}.csv'.format(i))
        if os.path.exists(out_path):
           print('Skipping existing file {}'.format(i))
           continue

        # Remove any old export so a failed DREAM.3D run cannot reuse it.
        if os.path.exists(output_file):
            os.remove(output_file)
        r = subprocess.run([path_to_dream3d+'PipelineRunner', '-p', pipeline], startupinfo=startupinfo)
        if r.returncode != 0 or not os.path.exists(output_file):
            raise RuntimeError('DREAM.3D failed for map {}'.format(i))
        if as_numpy:
            im = np.genfromtxt(output_file, skip_header=1, delimiter=',', usecols=(1,2,3))
            imshape = int(np.sqrt(len(im)))
            im = im.reshape(imshape, imshape, 3).astype(np.float32)
            np.save(datadir+'test_generation{}.npy'.format(i), im)
        else:
            move(output_file, datadir+'{}.csv'.format(i))
        print('Completed file {} of {}'.format(i, num_files+start_num-1))

    return 0

if __name__ == '__main__':
    here = os.path.dirname(os.path.abspath(__file__))
    gen_data(
        datadir=here,
        num_files=10,
        pipeline=os.path.join(here, 'clean 256by256.json'),
        output_file=os.path.join(here, 'clean 256by256 temp.csv'),
        path_to_dream3d='/Applications/DREAM3D.app/Contents/bin/',
        start_num=1,
        as_numpy=True
    )
