from __future__ import annotations

import html
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from io import BytesIO
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "presentation"
FIG = ROOT / "reports" / "figures"
EMU = 914400
SW, SH = 13.333333 * EMU, 7.5 * EMU
NAVY, TEAL, MINT, PALE, GRAY, RED, AMBER = "17324D", "07878C", "E2F2F1", "F3F6F8", "496174", "C54A4A", "D99A32"
FONT = "Arial"
MEDIA={"plastic_01_class_distribution.png":"rId2", "secom_01_class_and_missing.png":"rId3", "plastic_shap_global_by_class.png":"rId2"}

def esc(s):
    return html.escape(str(s), quote=True)

def xfrm(x, y, w, h):
    return f'<a:xfrm><a:off x="{int(x*EMU)}" y="{int(y*EMU)}"/><a:ext cx="{int(w*EMU)}" cy="{int(h*EMU)}"/></a:xfrm>'

class Slide:
    def __init__(self, title, kicker="AIML · CS-E"):
        self.items=[]; self.prims=[]; self.title=title
        self.rect(0,0,13.333,7.5,"FFFFFF",line="FFFFFF")
        self.rect(0,0.0,0.13,7.5,TEAL,line=TEAL)
        self.text(kicker.upper(),0.58,0.32,12.1,0.26,11,TEAL,bold=True)
        self.text(title,0.58,0.72,12.1,0.58,28,NAVY,bold=True)
        self.rect(0.58,1.44,12.1,0.025,"DDE5EA",line="DDE5EA")
    def rect(self,x,y,w,h,fill,line=None,round=False,stroke=0):
        geom="roundRect" if round else "rect"; line=line or fill
        self.prims.append(("rect",x,y,w,h,fill,line,stroke,round))
        self.items.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{len(self.items)+2}" name="Shape {len(self.items)+1}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(x,y,w,h)}<a:prstGeom prst="{geom}"><a:avLst/></a:prstGeom><a:solidFill><a:srgbClr val="{fill}"/></a:solidFill><a:ln w="{int(stroke*EMU)}"><a:solidFill><a:srgbClr val="{line}"/></a:solidFill></a:ln></p:spPr><p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>')
    def text(self,s,x,y,w,h,size=20,color=NAVY,bold=False,align="l",valign="ctr",italic=False):
        self.prims.append(("text",s,x,y,w,h,size,color,bold,align,valign,italic))
        runs=[]
        for i,line in enumerate(str(s).split("\n")):
            if i: runs.append('<a:br/>')
            runs.append(f'<a:r><a:rPr lang="en-US" sz="{int(size*100)}" b="{1 if bold else 0}" i="{1 if italic else 0}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill><a:latin typeface="{FONT}"/></a:rPr><a:t xml:space="preserve">{esc(line)}</a:t></a:r>')
        body=f'<a:bodyPr wrap="square" anchor="{valign}" lIns="0" rIns="0" tIns="0" bIns="0"/><a:lstStyle/><a:p><a:pPr algn="{align}"/><a:endParaRPr lang="en-US" sz="{int(size*100)}"/></a:p>'
        body=body.replace('</a:p>', ''.join(runs)+'</a:p>',1)
        self.items.append(f'<p:sp><p:nvSpPr><p:cNvPr id="{len(self.items)+2}" name="Text {len(self.items)+1}"/><p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>{xfrm(x,y,w,h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr><p:txBody>{body}</p:txBody></p:sp>')
    def image(self,path,x,y,w,h):
        name=Path(path).name
        rid=MEDIA[name]
        self.prims.append(("image",str(path),x,y,w,h))
        self.items.append(f'<p:pic><p:nvPicPr><p:cNvPr id="{len(self.items)+2}" name="{esc(name)}"/><p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr><p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill><p:spPr>{xfrm(x,y,w,h)}<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></p:spPr></p:pic>')
    def footer(self,n,source):
        self.rect(0.58,7.06,12.1,0.015,"DDE5EA",line="DDE5EA")
        self.text(source,0.58,7.12,11.3,0.2,9,GRAY)
        self.text(f"{n:02d}",12.1,7.1,0.55,0.24,10,TEAL,bold=True,align="r")
    def xml(self):
        return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>{''.join(self.items)}</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>'''

def slide(title): return Slide(title)
slides=[]; notes=[]; sources=[]
def add(s, note, src): s.footer(len(slides)+1,src); slides.append(s); notes.append(note); sources.append(src)

# 1 Cover
s=Slide("", "")
s.items=s.items[:2];s.prims=s.prims[:2]
s.rect(8.0,0,5.33,7.5,NAVY,line=NAVY)
s.text("AIML · CS-E",.72,.52,6.5,.35,14,TEAL,True)
s.text("Intelligent Manufacturing\nQuality Control",.72,1.58,6.9,1.5,34,NAVY,True,valign="ctr")
s.text("Machine learning for plastic road-lens quality",.72,3.45,6.5,.65,20,GRAY)
s.text("Swapnil Gupta · 1RV24CS294\nSuhaas Raju Kiran · 1RV24CS286",.72,4.82,6.9,.9,20,NAVY,True)
s.text("PREDICT  →  EXPLAIN\nRECOMMEND  →  VALIDATE",8.58,2.12,4.0,1.15,22,"FFFFFF",True)
s.rect(8.58,3.63,3.8,0.05,TEAL,line=TEAL)
add(s,"We built a machine-learning workflow to classify road-lens quality and explain its predictions. We also tested whether the same workflow could run on a separate semiconductor dataset.","REPORT.md · project overview")

# 2 Problem
s=slide("Can process data help flag quality risk?")
s.text("A moulded lens receives one of four quality labels",0.7,1.72,11.8,0.42,21,GRAY)
labels=[("WASTE","Below standard",RED),("ACCEPTABLE","Meets minimum",AMBER),("TARGET","Desired range",TEAL),("INEFFICIENT","Too much resource",GRAY)]
for i,(a,b,c) in enumerate(labels):
    x=.7+i*3.05;s.rect(x,2.45,2.72,1.38,"F7F9FA",line="DDE5EA",round=True)
    s.text(a,x+.15,2.68,2.42,.32,20,c,True,align="ctr")
    s.text(b,x+.15,3.1,2.42,.35,20,NAVY,align="ctr")
s.text("We ask three practical questions",.7,4.12,5.8,.42,22,NAVY,True)
s.text("1  Which model predicts the class best?\n2  Which inputs influence each prediction?\n3  Can a feasible setting improve the model’s score?",.8,4.82,11.6,1.45,20,NAVY)
add(s,"The primary task predicts one of four uniformity classes from process settings. We then explain the prediction and search for a nearby setting that the model scores better.","paper/main.tex · Sections IV–V; REPORT.md · project overview")

# 3 datasets
s=slide("Two datasets test the workflow")
s.rect(.72,1.78,5.78,4.85,"F3F6F8",line="E0E7EC",round=True)
s.rect(6.8,1.78,5.78,4.85,"F3F6F8",line="E0E7EC",round=True)
s.text("PLASTIC ROAD LENSES",1.02,2.05,5.1,.43,20,TEAL,True)
s.text("1,451 lenses\n13 process inputs\n4 classes · 5 production days\nPrimary prediction task\nNo missing values",1.02,2.68,5.0,2.0,20,NAVY)
s.text("SECOM SEMICONDUCTOR",7.1,2.05,5.1,.43,20,TEAL,True)
s.text("1,567 production records\n590 anonymous sensors\n104 failures (6.6%)\nExternal validation only",7.1,2.68,5.0,2.0,20,NAVY)
s.text("Lens class counts",1.02,4.78,5.15,.26,14,GRAY,True,align="ctr")
base=6.25
for i,(lab,val,col) in enumerate([("Waste",370,RED),("Accept.",406,AMBER),("Target",310,TEAL),("Ineff.",365,GRAY)]):
    x=1.55+i*1.12;bh=val/406*.91
    s.rect(x,base-bh,.48,bh,col,line=col)
    s.text(str(val),x-.14,base-bh-.27,.76,.24,14,NAVY,True,align="ctr")
    s.text(lab,x-.3,base+.05,1.08,.24,13,GRAY,align="ctr")
s.text("SECOM pass / fail records",7.1,4.78,5.15,.26,14,GRAY,True,align="ctr")
base=6.25
for x,lab,val,col in [(8.15,"Pass",1463,TEAL),(10.35,"Fail",104,RED)]:
    bh=val/1463*.91
    s.rect(x,base-bh,.72,bh,col,line=col)
    s.text(f"{val:,}",x-.17,base-bh-.27,1.06,.24,14,NAVY,True,align="ctr")
    s.text(lab,x-.16,base+.05,1.04,.24,13,GRAY,align="ctr")
add(s,"The lens data are the main use case, with 13 process inputs and four quality groups. SECOM is a separate, harder validation set with many sensors and relatively few failures.","paper/main.tex · Section V and Table II; REPORT.md · Section 9")

# 4 pipeline
s=slide("One pipeline connects prediction to validation")
steps=[("01","Prepare","Clean data\nSplit data"),("02","Compare","Tune model\n5-fold CV"),("03","Explain","Use SHAP\nExplain"),("04","Recommend","Find nearby\nsettings"),("05","Validate","Test on\nSECOM")]
for i,(num,head,desc) in enumerate(steps):
    x=.67+i*2.53
    s.rect(x,2.2,2.18,2.3,"F3F6F8",line="DCE5E9",round=True)
    s.text(num,x+.15,2.44,1.85,.38,16,TEAL,True,align="ctr")
    s.text(head,x+.13,2.98,1.9,.4,20,NAVY,True,align="ctr")
    s.text(desc,x+.15,3.58,1.88,.68,20,GRAY,align="ctr")
    if i<4:
        s.text("→",x+2.17,3.04,.34,.45,24,TEAL,True,align="ctr")
s.text("Train-only model selection keeps the held-out test set for reporting.",.85,5.35,11.65,.65,20,NAVY,True,align="ctr")
add(s,"The steps use the same order on the lens data and SECOM. Model tuning and selection happen on training data, and the test set is kept for final reporting.","paper/main.tex · Sections VII–IX; paper/main.tex · Fig. 1")

# 5 models
s=slide("We compare six common classifiers")
models=[("Logistic regression","Linear baseline"),("Decision tree","One split tree"),("Random forest","Many trees averaged"),("SVM","Margin-based model"),("XGBoost","Boosted trees"),("MLP","Neural network")]
for i,(m,d) in enumerate(models):
    x=.82+(i%3)*4.08;y=1.95+(i//3)*1.64
    s.rect(x,y,3.68,1.24,"F3F6F8",line="DDE5EA",round=True)
    s.text(m,x+.2,y+.18,3.25,.4,20,NAVY,True)
    s.text(d,x+.2,y+.62,3.25,.42,20,GRAY)
s.text("15 random-search settings per model · stratified 5-fold cross-validation",.82,5.55,11.8,.48,20,TEAL,True,align="ctr")
add(s,"We compare linear, tree, margin-based, boosted and neural models. Hyperparameters are chosen by randomized search and five-fold cross-validation on the training set.","paper/main.tex · Sections VIII–IX; Table IV")

# 6 results table and simple bars
s=slide("Tree ensembles lead on the lens test set")
s.text("Held-out metrics (macro averages; ROC-AUC is one-vs-rest)",.72,1.72,11.8,.36,20,GRAY)
rows=[("Logistic regression","0.828","0.829","0.949"),("Decision tree","0.921","0.920","0.960"),("Random forest","0.931","0.929","0.988"),("SVM","0.921","0.920","0.984"),("XGBoost","0.935","0.933","0.987"),("MLP","0.924","0.923","0.976")]
cols=[.86,5.35,7.6,9.78]; widths=[4.3,2.0,2.0,2.2]
heads=["Model","Accuracy","Macro F1","ROC-AUC"]
for j,h in enumerate(heads):
    s.rect(cols[j],2.2,widths[j],.48,NAVY,line=NAVY)
    s.text(h,cols[j]+.12,2.24,widths[j]-.22,.34,20,"FFFFFF",True)
for i,row in enumerate(rows):
    y=2.68+i*.52; fill="E2F2F1" if row[0] in ("Random forest","XGBoost") else ("F3F6F8" if i%2==0 else "FFFFFF")
    for j,val in enumerate(row):
        s.rect(cols[j],y,widths[j],.49,fill,line="FFFFFF")
        s.text(val,cols[j]+.12,y+.06,widths[j]-.22,.36,20,TEAL if j==0 and fill=="E2F2F1" else NAVY,j==0)
s.text("Random forest selected by the pre-set CV rule; XGBoost is nearly tied.",.86,6.02,11.6,.45,20,TEAL,True,align="ctr")
add(s,"XGBoost has the highest test macro F1 at 0.933, while random forest reaches 0.929. The pre-declared selection rule chooses random forest because their cross-validation F1 scores are effectively tied, and random forest has slightly higher cross-validation ROC-AUC.","paper/main.tex · Table V and Section XIII; REPORT.md · Section 15")

# 7 explainability
s=slide("SHAP highlights the inputs the model uses")
s.image(FIG/"plastic_shap_global_by_class.png",.72,1.75,7.0,4.85)
s.text("Global mean |SHAP|",8.15,1.9,4.4,.38,20,TEAL,True)
for i,(name,val) in enumerate([("Cycle time","0.098"),("Plasticizing time","0.066"),("Filling time","0.048"),("Injection pressure peak","0.044")]):
    y=2.55+i*.72
    s.text(name,8.15,y,3.4,.36,20,NAVY)
    s.text(val,11.35,y,1.0,.36,20,TEAL,True,align="r")
s.rect(8.12,5.62,4.3,.72,"FFF3E5",line="F4D6A5",round=True)
s.text("SHAP shows association,\nnot causation.",8.32,5.68,3.9,.62,20,NAVY,True)
add(s,"SHAP estimates how much each feature contributes to a model prediction. Cycle time ranks first overall, but it may reflect production runs rather than a direct physical cause.","paper/main.tex · Section XI and Fig. 5; REPORT.md · Section 16; reports/figures/plastic_shap_global_by_class.png")

# 8 recommendation
s=slide("Recommendations are feasible model hypotheses")
s.text("For 233 test lenses not already predicted as Target",.78,1.73,11.9,.38,20,GRAY)
metrics=[("Mean predicted Waste","29.8%","8.6%"),("Mean predicted Target","2.4%","54.1%"),("Predicted Target","0%","79.4%")]
for i,(label,before,after) in enumerate(metrics):
    y=2.3+i*.9;s.text(label,.9,y,3.1,.4,20,NAVY,True)
    s.rect(4.15,y+.05,3.05,.32,"E6EAED",line="E6EAED",round=True)
    s.text(before,4.28,y-.02,1.1,.4,20,GRAY,True)
    s.text("→",7.38,y-.02,.45,.36,20,TEAL,True,align="ctr")
    s.rect(7.95,y+.05,3.1,.32,MINT,line=MINT,round=True)
    s.text(after,8.12,y-.02,1.2,.4,20,TEAL,True)
s.text("97.0% had an improved model score · median setting change: 2.5%",.9,5.18,11.5,.45,20,TEAL,True)
s.rect(.84,5.84,11.7,.82,"FFF3E5",line="F4D6A5",round=True)
s.text("These are predicted gains, not results measured on a machine. Physical trials are still needed.",1.08,5.9,11.2,.7,20,NAVY,True,align="ctr")
add(s,"The recommender searches within observed parameter ranges and rejects settings too far from the training data. These numbers are model predictions; they do not prove that running the suggested settings improves real production.","paper/main.tex · Tables VI–VII and Section XIII; REPORT.md · Section 17")

# 9 Demo
s=slide("Demo: run the Streamlit quality app")
s.text("From the project folder",.85,1.85,4.2,.42,20,TEAL,True)
s.rect(.85,2.45,7.15,1.2,NAVY,line=NAVY,round=True)
s.text("python run_pipeline.py",1.15,2.82,6.5,.4,21,"FFFFFF",True)
s.rect(.85,3.95,7.15,1.2,NAVY,line=NAVY,round=True)
s.text("streamlit run app.py",1.15,4.32,6.5,.4,21,"FFFFFF",True)
s.text("The app includes",8.55,1.92,3.6,.42,20,TEAL,True)
s.text("- Model comparison\n- Quality prediction\n- SHAP explanations\n- Process recommendation\n- SECOM validation",8.55,2.58,3.8,2.4,20,NAVY)
s.text("The pipeline must finish first so the app has its model files and results.",.9,5.78,11.5,.45,20,GRAY)
add(s,"First run the pipeline to create model artifacts and result files. Then start the Streamlit app and open the local address printed in the terminal.","app.py · module docstring and page menu; REPORT.md · Sections 1 and 19")

# 10 limitations
s=slide("What this study cannot establish")
limits=[("Small primary sample","1,451 samples from one machine and product"),("Possible run effects","Production day is unavailable for grouped testing"),("No causal proof","Predictions and SHAP describe associations"),("Recommendations untested","Suggested settings need physical trials"),("SECOM is difficult","104 failures; anonymous sensors; no drift test")]
for i,(head,desc) in enumerate(limits):
    y=1.82+i*.91
    s.rect(.9,y,.16,.56,TEAL,line=TEAL)
    s.text(head,1.28,y,3.1,.68,20,NAVY,True)
    s.text(desc,4.25,y,7.9,.68,20,GRAY)
s.text("SECOM tests the method, not lens settings.",.92,6.28,11.6,.55,20,TEAL,True)
add(s,"Both data sets are public, and the lens data come from one product and machine. The recommendations have not been tested on a physical process, and SECOM’s anonymous sensors do not support process changes.","paper/main.tex · Section XV; REPORT.md · Section 21")

# 11 conclusion
s=slide("A useful workflow, with a clear next step")
s.text("WHAT WE FOUND",.9,1.9,3.3,.38,20,TEAL,True)
s.text("Tree models classify lens quality well.\nSHAP shows which inputs the model relies on.\nA constrained search suggests nearby settings.\nThe same workflow runs on SECOM, with lower scores.",.9,2.48,6.5,2.45,20,NAVY)
s.rect(7.9,1.92,4.4,3.6,"F3F6F8",line="E0E7EC",round=True)
s.text("NEXT",8.25,2.3,3.7,.38,20,TEAL,True)
s.text("Run machine trials.\n\nAdd production-run IDs\nand grouped validation.\n\nMeasure uncertainty.",8.25,2.95,3.65,2.15,20,NAVY)
s.text("Thank you",.9,5.85,3.1,.6,26,NAVY,True)
add(s,"The main result is a complete predict, explain and recommend workflow, with performance that depends on the manufacturing domain. The next step is a controlled machine trial with stronger validation by production run.","paper/main.tex · Sections XVI–XVII; REPORT.md · Sections 22–23")

# Media relationships
def notes_xml(i,note,src):
    paras=[note,"Sources: "+src]
    body=[]
    for p in paras:
        body.append('<a:p><a:r><a:rPr lang="en-US" sz="1400"/><a:t>'+esc(p)+'</a:t></a:r><a:endParaRPr lang="en-US"/></a:p>')
    return f'''<?xml version="1.0" encoding="UTF-8" standalone="yes"?><p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr><p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/><p:cNvSpPr><a:ph type="sldImg"/></p:cNvSpPr><p:nvPr/></p:nvSpPr><p:spPr/></p:sp><p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/><p:cNvSpPr><a:ph type="body" idx="1"/></p:cNvSpPr><p:nvPr/></p:nvSpPr><p:spPr/><p:txBody><a:bodyPr/><a:lstStyle/>{''.join(body)}</p:txBody></p:sp></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'''

def rels(items): return '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'+''.join(f'<Relationship Id="{rid}" Type="{typ}" Target="{target}"/>' for rid,typ,target in items)+'</Relationships>'

def pdf_text(value):
    return str(value).replace("→","-").replace("·","|").replace("–","-").replace("—","-").replace("’","'").replace("‘","'").replace("≥",">=").replace("≤","<=").replace("−","-").replace("ϕ","phi").encode("cp1252","replace").decode("cp1252")

def pdf_string(value):
    return "("+pdf_text(value).replace("\\","\\\\").replace("(","\\(").replace(")","\\)")+ ")"

def pdf_color(hexcol): return tuple(int(hexcol[i:i+2],16)/255 for i in (0,2,4))

def make_pdf(path):
    objects=[]
    def obj(data): objects.append(data if isinstance(data,bytes) else data.encode("latin1")); return len(objects)
    font_regular=obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    font_bold=obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
    font_italic=obj("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Oblique /Encoding /WinAnsiEncoding >>")
    image_ids={}
    for idx,name in enumerate(MEDIA,1):
        im=Image.open(FIG/name).convert("RGB"); buf=BytesIO(); im.save(buf,format="JPEG",quality=92)
        data=buf.getvalue()
        image_ids[str(FIG/name)]=obj(f"<< /Type /XObject /Subtype /Image /Width {im.width} /Height {im.height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length {len(data)} >>\nstream\n".encode()+data+b"\nendstream")
    pages=[]
    pagew,pageh=960,540
    for sl in slides:
        commands=[]; used=set()
        for p in sl.prims:
            if p[0]=="rect":
                _,x,y,w,h,fill,line,stroke,rounded=p
                r,g,b=pdf_color(fill); commands.append(f"{r:.4f} {g:.4f} {b:.4f} rg")
                if stroke:
                    lr,lg,lb=pdf_color(line); commands.append(f"{lr:.4f} {lg:.4f} {lb:.4f} RG {stroke*72:.2f} w")
                commands.append(f"{x*72:.2f} {pageh-(y+h)*72:.2f} {w*72:.2f} {h*72:.2f} re {'B' if stroke else 'f'}")
            elif p[0]=="text":
                _,txt,x,y,w,h,size,color,bold,align,valign,italic=p
                r,g,b=pdf_color(color); font="F2" if bold else ("F3" if italic else "F1")
                rawlines=pdf_text(txt).split("\n"); fs=size
                maxchars=max(1,int(w*72/(fs*0.53)))
                lines=[]
                for rawline in rawlines:
                    words=rawline.split(); cur=""
                    for word in words:
                        trial=(cur+" "+word).strip()
                        if cur and len(trial)>maxchars:
                            lines.append(cur);cur=word
                        else: cur=trial
                    lines.append(cur)
                leading=fs*1.16; block=len(lines)*leading
                baseline=pageh-(y*72+(h*72-block)/2)-fs
                for li,line in enumerate(lines):
                    approx=len(line)*fs*0.53
                    tx=x*72+ (w*72-approx)/2 if align=="ctr" else (x*72+w*72-approx if align=="r" else x*72)
                    yy=baseline-li*leading
                    commands.append(f"{r:.4f} {g:.4f} {b:.4f} rg BT /{font} {fs:.2f} Tf 1 0 0 1 {tx:.2f} {yy:.2f} Tm {pdf_string(line)} Tj ET")
            else:
                _,imgpath,x,y,w,h=p; iid=image_ids[imgpath]; used.add((iid,"Im"+str(list(image_ids.values()).index(iid)+1)))
                image=Image.open(imgpath); iw,ih=image.size; scale=min(w*72/iw,h*72/ih); dw,dh=iw*scale,ih*scale
                dx=x*72+(w*72-dw)/2; dy=pageh-(y*72+(h*72+dh)/2)
                label="Im"+str(list(image_ids.values()).index(iid)+1)
                commands.append(f"q {dw:.2f} 0 0 {dh:.2f} {dx:.2f} {dy:.2f} cm /{label} Do Q")
        content="\n".join(commands).encode("latin1",errors="replace")
        contentid=obj(f"<< /Length {len(content)} >>\nstream\n".encode()+content+b"\nendstream")
        xobjects=" ".join(f"/{label} {iid} 0 R" for iid,label in sorted(used,key=lambda a:a[1]))
        pageid=obj(f"<< /Type /Page /Parent PAGES 0 R /MediaBox [0 0 {pagew} {pageh}] /Resources << /Font << /F1 {font_regular} 0 R /F2 {font_bold} 0 R /F3 {font_italic} 0 R >> /XObject << {xobjects} >> >> /Contents {contentid} 0 R >>")
        pages.append(pageid)
    pagesid=len(objects)+1
    objects.append((f"<< /Type /Pages /Count {len(pages)} /Kids ["+" ".join(f"{p} 0 R" for p in pages)+"] >>").encode())
    for pageid in pages:
        objects[pageid-1]=objects[pageid-1].replace(b"PAGES 0 R",f"{pagesid} 0 R".encode())
    root=obj(f"<< /Type /Catalog /Pages {pagesid} 0 R >>")
    with open(path,"wb") as f:
        f.write(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"); offsets=[0]
        for i,data in enumerate(objects,1):
            offsets.append(f.tell()); f.write(f"{i} 0 obj\n".encode()); f.write(data); f.write(b"\nendobj\n")
        start=f.tell(); f.write(f"xref\n0 {len(objects)+1}\n0000000000 65535 f \n".encode())
        for off in offsets[1:]: f.write(f"{off:010d} 00000 n \n".encode())
        f.write(f"trailer\n<< /Size {len(objects)+1} /Root {root} 0 R >>\nstartxref\n{start}\n%%EOF".encode())

def build():
    ppt=OUT/"AIML-EL.pptx"
    with zipfile.ZipFile(ppt,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml",'''<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Default Extension="png" ContentType="image/png"/><Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/><Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/><Override PartName="/ppt/slideLayouts/slideLayout1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/><Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>'''+''.join(f'<Override PartName="/ppt/slides/slide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/><Override PartName="/ppt/notesSlides/notesSlide{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>' for i in range(1,len(slides)+1))+'''<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/></Types>''')
        z.writestr("_rels/.rels",rels([("rId1","http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument","ppt/presentation.xml")]))
        ids=''.join(f'<p:sldId id="{255+i}" r:id="rId{i}"/>' for i in range(1,len(slides)+1))
        z.writestr("ppt/presentation.xml",f'''<?xml version="1.0" encoding="UTF-8"?><p:presentation xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rId30"/></p:sldMasterIdLst><p:notesMasterIdLst><p:notesMasterId r:id="rId31"/></p:notesMasterIdLst><p:sldIdLst>{ids}</p:sldIdLst><p:sldSz cx="{int(SW)}" cy="{int(SH)}" type="screen16x9"/><p:notesSz cx="6858000" cy="9144000"/><p:defaultTextStyle/></p:presentation>''')
        presrels=[(f"rId{i}","http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide",f"slides/slide{i}.xml") for i in range(1,len(slides)+1)]+[("rId30","http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster","slideMasters/slideMaster1.xml"),("rId31","http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster","notesMasters/notesMaster1.xml"),("rId32","http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme","theme/theme1.xml")]
        z.writestr("ppt/_rels/presentation.xml.rels",rels(presrels))
        z.writestr("ppt/slideMasters/slideMaster1.xml",'''<?xml version="1.0" encoding="UTF-8"?><p:sldMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMap accent1="07878C" accent2="17324D" accent3="D99A32" accent4="C54A4A" accent5="496174" accent6="E2F2F1" bg1="FFFFFF" bg2="F3F6F8" tx1="17324D" tx2="496174" folHlink="07878C" hlink="07878C" dk1="17324D" dk2="496174" lt1="FFFFFF" lt2="F3F6F8"/><p:sldLayoutIdLst><p:sldLayoutId id="1" r:id="rId1"/></p:sldLayoutIdLst><p:txStyles><p:titleStyle/><p:bodyStyle/><p:otherStyle/></p:txStyles></p:sldMaster>''')
        z.writestr("ppt/slideMasters/_rels/slideMaster1.xml.rels",rels([("rId1","http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout","../slideLayouts/slideLayout1.xml")]))
        z.writestr("ppt/slideLayouts/slideLayout1.xml",'''<?xml version="1.0" encoding="UTF-8"?><p:sldLayout xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" type="blank" preserve="1"><p:cSld name="Blank"><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sldLayout>''')
        z.writestr("ppt/slideLayouts/_rels/slideLayout1.xml.rels",rels([("rId1","http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster","../slideMasters/slideMaster1.xml")]))
        z.writestr("ppt/theme/theme1.xml",'''<?xml version="1.0" encoding="UTF-8"?><a:theme xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" name="AIML"><a:themeElements><a:clrScheme name="AIML"><a:dk1><a:srgbClr val="17324D"/></a:dk1><a:lt1><a:srgbClr val="FFFFFF"/></a:lt1><a:dk2><a:srgbClr val="496174"/></a:dk2><a:lt2><a:srgbClr val="F3F6F8"/></a:lt2><a:accent1><a:srgbClr val="07878C"/></a:accent1><a:accent2><a:srgbClr val="17324D"/></a:accent2><a:accent3><a:srgbClr val="D99A32"/></a:accent3><a:accent4><a:srgbClr val="C54A4A"/></a:accent4><a:accent5><a:srgbClr val="496174"/></a:accent5><a:accent6><a:srgbClr val="E2F2F1"/></a:accent6><a:hlink><a:srgbClr val="07878C"/></a:hlink><a:folHlink><a:srgbClr val="496174"/></a:folHlink></a:clrScheme><a:fontScheme name="AIML"><a:majorFont><a:latin typeface="Arial"/></a:majorFont><a:minorFont><a:latin typeface="Arial"/></a:minorFont></a:fontScheme><a:fmtScheme name="AIML"><a:fillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:fillStyleLst><a:lnStyleLst><a:ln w="6350"><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:ln></a:lnStyleLst><a:effectStyleLst><a:effectStyle><a:effectLst/></a:effectStyle></a:effectStyleLst><a:bgFillStyleLst><a:solidFill><a:schemeClr val="phClr"/></a:solidFill></a:bgFillStyleLst></a:fmtScheme></a:themeElements></a:theme>''')
        z.writestr("ppt/notesMasters/notesMaster1.xml",'''<?xml version="1.0" encoding="UTF-8"?><p:notesMaster xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main"><p:cSld><p:spTree><p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr><p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr></p:spTree></p:cSld><p:clrMap accent1="07878C" accent2="17324D" accent3="D99A32" accent4="C54A4A" accent5="496174" accent6="E2F2F1" bg1="FFFFFF" bg2="F3F6F8" tx1="17324D" tx2="496174" folHlink="07878C" hlink="07878C" dk1="17324D" dk2="496174" lt1="FFFFFF" lt2="F3F6F8"/><p:notesStyle/></p:notesMaster>''')
        z.writestr("ppt/notesMasters/_rels/notesMaster1.xml.rels",rels([("rId1","http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme","../theme/theme1.xml")]))
        for i,s in enumerate(slides,1):
            z.writestr(f"ppt/slides/slide{i}.xml",s.xml())
            rs=[("rId1","http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout","../slideLayouts/slideLayout1.xml"),("rId2","http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide",f"../notesSlides/notesSlide{i}.xml")]
            if i==3: rs += [(MEDIA["plastic_01_class_distribution.png"],"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image","../media/plastic_01_class_distribution.png"),(MEDIA["secom_01_class_and_missing.png"],"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image","../media/secom_01_class_and_missing.png")]
            if i==7: rs += [(MEDIA["plastic_shap_global_by_class.png"],"http://schemas.openxmlformats.org/officeDocument/2006/relationships/image","../media/plastic_shap_global_by_class.png")]
            z.writestr(f"ppt/slides/_rels/slide{i}.xml.rels",rels(rs))
            z.writestr(f"ppt/notesSlides/notesSlide{i}.xml",notes_xml(i,notes[i-1],sources[i-1]))
            z.writestr(f"ppt/notesSlides/_rels/notesSlide{i}.xml.rels",rels([("rId1","http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster","../notesMasters/notesMaster1.xml"),("rId2","http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide",f"../slides/slide{i}.xml")]))
        for name in MEDIA: z.write(FIG/name,"ppt/media/"+name)
        z.writestr("docProps/core.xml",'''<?xml version="1.0" encoding="UTF-8"?><cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" xmlns:dc="http://purl.org/dc/elements/1.1/"><dc:title>AIML EL · Manufacturing Quality Control</dc:title><dc:creator>Swapnil Gupta and Suhaas Raju Kiran</dc:creator></cp:coreProperties>''')
        z.writestr("docProps/app.xml",f'''<?xml version="1.0" encoding="UTF-8"?><Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"><Application>Microsoft PowerPoint</Application><Slides>{len(slides)}</Slides></Properties>''')
    return ppt

if __name__=="__main__":
    ppt=build()
    make_pdf(OUT/"AIML-EL.pdf")
    print(ppt)
