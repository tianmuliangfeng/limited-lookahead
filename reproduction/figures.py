"""Redraw the vector diagrams. Supply an installed Times New Roman directory via TNR_DIR."""
import os
from pathlib import Path
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics as metrics
from reportlab.pdfbase.ttfonts import TTFont

dest = Path(__file__).resolve().parents[1] / 'source'
dest.mkdir(exist_ok=True)
fonts=Path(os.getenv('TNR_DIR',str(Path(os.getenv('WINDIR','.'))/'Fonts')))
for font,f in [('roman','times.ttf'),('bold','timesbd.ttf'),('italic','timesi.ttf')]:
    metrics.registerFont(TTFont(font,str(fonts/f)))
# Tsinghua purple, RGB (102, 8, 116). Geometry and dashed edges survive grayscale.
# https://vi.tsinghua.edu.cn/gk/xxbz/scgf.htm
purple=colors.HexColor('#660874')
ink, pale, neutral, faded, ghost = (colors.HexColor(c) for c in
    ['#302535','#F3E9F5','#F0EFF1','#534D58','#88828D'])
white=colors.white
def page(name,h):
    p=canvas.Canvas(str(dest/(name+'.pdf')), pagesize=(432,h), invariant=True, initialFontName='roman')
    p.setTitle(name)
    return p
def label(x,y,s,f='roman',sz=10.5,col=ink):
    p.setFillColor(col);p.setFont(f,sz);p.drawCentredString(x,y,s)
def line(x,y,w,h,on=True,width=1.15,col=purple):
    p.setLineWidth(width);p.setStrokeColor(col if on else ghost)
    if not on:p.setDash(3,2.4)
    p.line(x,y,w,h);p.setDash()
def node(x,y,s,on=True):
    p.setFillColor(pale if on else white)
    p.setStrokeColor(purple if on else ghost);p.setLineWidth(1 if on else .75)
    p.roundRect(x-18,y-8,36,16,4,stroke=1,fill=1)
    label(x,y-3.7,s,'bold' if on else 'roman',10.8,purple if on else faded)
p=page('choices',121)
# The leftmost leaf is two steps left of the root, the rightmost child
# one step right. Center the full span under each title, with a white gutter.
for center,greedy in [(108,True),(324,False)]:
    x=center+41/2
    label(center,111,'Keep one branch at the root' if greedy else 'Keep both branches at the root','bold',11.4,purple)
    line(x,94,x-41,61);line(x,94,x+41,61,not greedy)
    for j in (-1,0,1):
        line(x-41,61,x-41+j*41,28,greedy or j<0)
    node(x,94,'1')
    node(x-41,61,'0.91');node(x+41,61,'0.09',not greedy)
    for j in (-1,0,1):
        node(x-41+j*41,28,['0.83','0.05','0.03'][j+1],greedy or j<0)
    label(center,2,'Three candidates' if greedy else 'Two candidates','bold',10.8,purple)
p.save()

p=page('exits',146)
def box(x,y,w,s,mode=0):
    p.setStrokeColor([faded,purple,faded][mode]);p.setLineWidth(.8)
    p.setFillColor([white,purple,neutral][mode]);p.roundRect(x-w/2,y-8,w,16,2,fill=1,stroke=1)
    label(x,y-3.35,s,'roman' if not mode else 'bold',10.2,[ink,white,ink][mode])
for x,i in [(107,0),(325,1)]:
    label(x,136,'Input '+str(i+1),'bold',11.4,purple)
    for j in range(3):
        xc=x+65*(j-1)
        line(x,115,xc,86,True,.85,purple)
        line(xc,86,xc,14,True,.85,purple)
    box(x,115,115,'Common gate')
    for j in range(3):
        xc=x+65*(j-1)
        box(xc,86,59,['','Exit 1','Exit 2'][j])
        if j==0:
            label(xc-4.4,82.65,'Set',sz=10.2)
            label(xc+6.8,82.65,'F','italic',10.2)
        box(xc,56,59,'Biased' if j==0 else 'Uniform',1 if j==0 else 0)
        box(xc,12,59,'Biased' if j==0 or j==i+1 else 'Uniform',1 if j==0 or j==i+1 else 2)
    line(x-102,34,x+102,34,False,.85)
    p.setFillColor(white);p.rect(x-43,26,86,15,stroke=0,fill=1)
    label(x,30.85,'Visibility limit','roman',10,faded)
line(216,4,216,143,True,.5,ghost)
p.save()
