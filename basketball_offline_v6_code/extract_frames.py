"""Extract numbered JPG frames, with optional temporal stride and reported FPS."""
import argparse,json
from pathlib import Path
import cv2,numpy as np

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('video',type=Path);p.add_argument('out',type=Path);p.add_argument('--stride',type=int,default=1);p.add_argument('--quality',type=int,default=95);a=p.parse_args()
    if a.stride<1 or not 1<=a.quality<=100:p.error('Invalid stride or JPEG quality')
    a.out.mkdir(parents=True,exist_ok=True)
    if any(a.out.iterdir()):p.error('Choose an empty output directory')
    cap=cv2.VideoCapture(str(a.video))
    if not cap.isOpened():p.error('Cannot open video')
    fps=cap.get(cv2.CAP_PROP_FPS)
    if fps<=0:p.error('Invalid source FPS')
    i=0;j=0
    try:
        while True:
            ok,frame=cap.read()
            if not ok:break
            if i%a.stride==0:
                j+=1;ok,data=cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,a.quality])
                if not ok:raise OSError('JPEG encoding failed')
                data.tofile(str(a.out/f'{j:06d}.jpg'))
            i+=1
    finally:cap.release()
    if not j:raise RuntimeError('No decodable frames')
    r={'source_fps':fps,'output_fps':fps/a.stride,'source_frames':i,'output_frames':j,'stride':a.stride};(a.out/'video_info.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
if __name__=='__main__':main()
