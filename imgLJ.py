from pathlib import Path
def mk輪播(IMG):
  輪播=[]
  for img in IMG:
    imgOBJ=Path(img)
    imgStem=imgOBJ.stem
    #base, ext=splitext(img)
    imgDct=dict(title=imgStem, img=img, text=imgStem, width='400', height='400')
    輪播.append(imgDct)
  return 輪播
