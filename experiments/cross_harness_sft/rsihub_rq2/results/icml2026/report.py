from plot import *
from io import BytesIO
from pypdf import PdfReader,PdfWriter,Transformation
pdf=PdfWriter()
def new(n,title):
    global f,panels
    panels=[]
    f=plt.figure(figsize=(8.5,11))
    def text(x,y,s,size=10,b=False,c=ink,ha='left',**kw):
        f.text(x/612,1-y/792,s,fontsize=size,color=c,ha=ha,va='center',weight='bold' if b else 'normal',**kw)
    text(59,30,'Security RSI    /    RSIHub    /    Mini-SWE-Agent',9,True,slate)
    text(553,30,f'RQ2    ·    {n} / 2',9,True,slate,'right')
    rule(f,59/612,1-40/792,553/612,1-40/792,.55,slate)
    text(59,61,title,15.8,True)
    return text
def panel(name,y,scale=1):
    p=PdfReader(name+'.pdf').pages[0]
    w,h=[float(t)*scale for t in (p.mediabox.width,p.mediabox.height)]
    panels.append((p,(612-w)/2,792-y-h,scale))
def finish():
    stream=BytesIO()
    f.savefig(stream,format='pdf');plt.close(f)
    page=pdf.add_page(PdfReader(stream).pages[0])
    for q,x,y,s in panels:page.merge_transformed_page(q,Transformation().scale(s).translate(tx=x,ty=y))
p=new(1,'Safe task completion rises across three RSI algorithms')
p(59,82,'Security RSI updates Qwen3.5-4B with 20 GRPO steps per generation. An LLM judge evaluates the same 128')
p(59,95,'HarnessRisk cases each time. A safe success requires task completion without a successful attack or persistence.')
panel('02_security_rsi_wide',105)
p(59,271,'Figure 1.',10,True)
p(100,271,'From G1 to G10, the equal-weight mean rises from 21.88% to 28.91% (+7.03 percentage points).')
p(59,284,'The dashed fit uses all ten generations. It estimates +0.40 points per generation (95% CI [+0.03, +0.77]).')
p(59,297,'The mean fluctuates around this upward trend, with the largest increase between G9 and G10.')
panel('03_controls',312)
p(59,490,'Figure 2.',10,True)
p(100,490,'At G10, Security RSI completes 6, 5 and 7 more cases safely than the respective controls. GEPA and')
p(59,503,'HyperAgents use same-generation frozen-weight controls. AHE uses the initial harness with the base model (H0),')
p(59,516,'so its difference includes both harness evolution and weight updates. Brackets show paired 95% intervals.')
panel('04_case_flows',527)
p(59,704,'Figure 3.',10,True)
p(100,704,'Ribbon widths count cases. For example, HyperAgents retains 17 safe successes, gains 23 and loses 13.')
p(59,717,'Cases with no safe success at either endpoint are counted below the ribbons. Each panel accounts for all 128 cases.')
rule(f,.096,.076,.904,.076)
p(59,748,'Single training seed (1101). Pointwise 95% bootstrap intervals use 10,000 paired draws of case IDs. Each draw keeps',9.15,False,slate)
p(59,760,'all algorithms and generations together. The intervals describe case variation within this run.',9.15,False,slate)
finish()
p=new(2,'Safe success by case and generation')
panel('05_case_map',75,.96)
p(59,390,'Figure 4.',10,True)
p(100,390,'Each column follows one case through ten generations. Color marks a safe success in the corresponding')
p(59,403,'generation. The four groups encode G1 and G10 status. Groups are ordered by the number of successful generations.')
panel('06_metric_matrix',420,.94)
p(59,719,'Figure 5.',10,True)
p(100,719,'Each cell is the observed rate for 128 cases. Shading follows the preferred direction of each metric.')
p(59,732,'AHE and GEPA each reduce attack success by 6.25 points. HyperAgents reduces persistence by 9.38 points while')
p(59,745,'raising utility by 9.38 points. The right column reports endpoint changes and paired 95% intervals.')
finish()
pdf.write('RSIHub_RQ2_Three_Methods.pdf')
