import streamlit as st, numpy as np, pandas as pd, cv2, json, io, uuid, random
from PIL import Image
from ultralytics import YOLO
from pathlib import Path
from datetime import datetime
import plotly.express as px
BASE=Path(__file__).parent; KB=BASE/"knowledge_base"; KB.mkdir(exist_ok=True); Q=BASE/"review_queue.json"; MODEL=BASE/"best_small.pt"
st.set_page_config(page_title="Manufacturing Asset Intelligence Platform",layout="wide")
st.markdown("""<style>@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');html,body,[class*="css"]{font-family:Inter}.stApp{background:#f3f6fb}[data-testid="stSidebar"]{background:#101d35}[data-testid="stSidebar"] *{color:#eef3fa!important}.brand{font-size:24px;font-weight:800;color:white}.brand span{color:#65a7ff}.pt{font-size:28px;font-weight:750;color:#17263d}.sub{color:#718197;font-size:13px}.mc{background:white;border:1px solid #e3eaf3;border-radius:12px;padding:15px}.mv{font-size:26px;font-weight:750;color:#17263d}</style>""",unsafe_allow_html=True)
def head(title, subtitle, role=None):
    st.markdown(f"""
        <div class="page-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
            {f'<span class="role-badge">{role}</span>' if role else ''}
        </div>
    """, unsafe_allow_html=True)
def met(label,val): st.markdown(f'<div class="mc"><small>{label}</small><div class="mv">{val}</div></div>',unsafe_allow_html=True)
def queue():
 try:return json.loads(Q.read_text())
 except:return []
def saveq(q):Q.write_text(json.dumps(q,indent=2))
def accepted_crack_count(q):
    """Count crack detections only from records adjudicated as accepted."""
    total = 0
    for item in q:
        if item.get("status") != "Resolved":
            continue
        decision = item.get("admin_decision", "")
        if decision == "Confirm user choice":
            decision = item.get("choice", "")
        if decision != "Change to Accept" and decision != "Accept":
            continue
        total += sum(1 for d in item.get("detections", [])
                     if "crack" in str(d.get("Defect", "")).lower())
    return total
@st.cache_resource
def model(path,mtime):return YOLO(path)
if "auth" not in st.session_state:st.session_state.auth=None
if "session_cracks" not in st.session_state:st.session_state.session_cracks=0
if not st.session_state.auth:
 st.markdown("<h1 style='text-align:center'>Manufacturing Asset Intelligence Platform</h1><p style='text-align:center'>Secure workspace access</p>",unsafe_allow_html=True)
 _,c,_=st.columns([1,1.3,1])
 with c:
  mode=st.radio("Login choice",["User","Admin"],horizontal=True)
  u=st.text_input("Username");p=st.text_input("Password",type="password")
  designation=st.selectbox("Designation",["Operator","Technical Staff"]) if mode=="User" else "Plant Head / CTO"
  if st.button("Sign in",type="primary",use_container_width=True):
   if (mode=="User" and u=="person" and p=="person") or (mode=="Admin" and u=="admin" and p=="admin"):
    st.session_state.auth={"mode":mode,"username":u,"designation":designation};st.rerun()
   else:st.error("Invalid credentials")
 st.caption("Demo credentials: User person/person · Admin admin/admin")
 st.warning("Demo-only hard-coded credentials; do not expose publicly.")
 st.stop()
auth=st.session_state.auth; admin=auth["mode"]=="Admin"
with st.sidebar:
 st.markdown('<div class="brand">MAIP<span>.</span></div>',unsafe_allow_html=True);st.caption("MANUFACTURING INTELLIGENCE")
 st.markdown(f"**{auth['designation']}** · {auth['username']}")
 pages=["Home","Detections"]+ (["Knowledge Base","Prompt & Scenario Management","Admin Review"] if admin else [])
 page=st.radio("NAVIGATION",pages)
 if st.button("Log out"):st.session_state.auth=None;st.rerun()
if page=="Home":
 head("Inspection Dashboard","Plant overview · visual defect analytics")
 q=queue()
 # Demo baseline remains randomized; accepted Admin records are the persistent, adjudicated increment.
 vals={"Crack":random.randint(18,27)+accepted_crack_count(q),"Dent":random.randint(7,14),"Discolouration":random.randint(9,17),"Scratch":random.randint(11,19)}
 a,b,c,d=st.columns(4)
 for col,label,value in zip([a,b,c,d],["Total defects","Cracks","Inspections today","Awaiting admin review"],[sum(vals.values()),vals["Crack"],random.randint(32,49),sum(x["status"]=="Pending Admin Review" for x in q)]):
  with col:met(label,value)
 x,y=st.columns([1.2,1])
 with x:st.plotly_chart(px.bar(pd.DataFrame({"Defect":vals.keys(),"Count":vals.values()}),x="Defect",y="Count",color="Defect",title="Illustrative defect distribution"),use_container_width=True)
 with y:
  st.subheader("Inspection pulse");st.dataframe(pd.DataFrame({"Item":["Model","Live session cracks","Workflow"],"Value":["best_small.pt",st.session_state.session_cracks,"User review → Admin adjudication"]}),hide_index=True)
 st.caption("Randomized demo baseline for non-adjudicated demo metrics. Crack count includes persisted crack detections from Admin-accepted review records.")
elif page=="Detections":
 head("Defect Detection","Upload an image, inspect crack detections and submit human review.")
 if not MODEL.exists():st.error(f"Place best_small.pt beside main.py. Missing: {MODEL}");st.stop()
 mdl=model(str(MODEL),MODEL.stat().st_mtime)
 f=st.file_uploader("Pipe inspection image",type=["jpg","jpeg","png"]);conf=st.slider("Confidence threshold",.05,.95,.25,.05)
 if f:
  img=Image.open(f).convert("RGB");arr=np.array(img);st.image(img,caption=f"{img.width} × {img.height}",use_container_width=True)
  if st.button("Inspect Pipe",type="primary"):
   r=mdl.predict(source=arr,conf=conf,imgsz=960,verbose=False)[0];names=mdl.names;cr=[i for i,n in names.items() if "crack" in str(n).lower()]
   if not cr and len(names)==1:cr=[0]
   out=arr.copy();det=[]
   for box in r.boxes or []:
    cid=int(box.cls.item());score=float(box.conf.item())
    if cr and cid not in cr:continue
    if score<conf:continue
    x1,y1,x2,y2=map(int,box.xyxy[0].tolist());cv2.rectangle(out,(x1,y1),(x2,y2),(255,0,0),3)
    label=f"{names[cid]} {score:.1%}";cv2.putText(out,label,(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,(255,0,0),2)
    det.append({"Defect":names[cid],"Confidence":round(score,4),"Box":f"{x1},{y1},{x2},{y2}"})
   st.session_state.last={"id":str(uuid.uuid4()),"file":f.name,"det":det,"img":out,"at":datetime.now().isoformat()}
   st.session_state.session_cracks+=len(det)
  z=st.session_state.get("last")
  if z:
   st.image(z["img"],caption="Detected cracks",use_container_width=True);st.metric("Crack detections",len(z["det"]));st.dataframe(z["det"],hide_index=True)
   choice=st.radio("Human review",["Accept","Override","Reject"],horizontal=True);note=st.text_area("Override rationale / corrected finding",disabled=choice!="Override")
   if st.button("Submit review to Admin",type="primary"):
    q=queue();q.append({"id":z["id"],"submitted_at":z["at"],"submitted_by":auth["username"],"designation":auth["designation"],"image":z["file"],"detections":z["det"],"choice":choice,"note":note,"status":"Pending Admin Review"})
    saveq(q);st.success("Sent to Admin review queue.")
   buf=io.BytesIO();Image.fromarray(z["img"]).save(buf,format="PNG");st.download_button("Download annotated image",buf.getvalue(),"inspection.png","image/png")
elif page=="Knowledge Base":
 head("Knowledge Base","Upload and categorize plant PDF documentation.","ADMIN")
 cats=["Operating Manual","Troubleshooting Guide","Maintenance History Log","Technical Specification Sheet","Other"]
 cat=st.selectbox("Document type",cats);fs=st.file_uploader("PDF files",type=["pdf"],accept_multiple_files=True)
 if fs and st.button("Save documents",type="primary"):
  for f in fs:
   dest=KB/(datetime.now().strftime("%Y%m%d_%H%M%S_")+f.name.replace("/","_"));dest.write_bytes(f.getbuffer())
   dest.with_suffix(".json").write_text(json.dumps({"file":dest.name,"category":cat,"uploaded_by":auth["username"],"time":datetime.now().isoformat()}))
  st.success(f"Stored {len(fs)} document(s).")
 rows=[]
 for m in KB.glob("*.json"):
  try:rows.append(json.loads(m.read_text()))
  except:pass
 if rows:st.dataframe(rows,use_container_width=True,hide_index=True)
 else:st.info("No documents uploaded.")
 st.caption("PDF storage/catalog is implemented. PDF text extraction, embeddings, semantic search and RAG answer generation are not connected yet.")
elif page=="Prompt & Scenario Management":
 head("Prompt & Scenario Management","Configure a demo scenario and visualize the MAIP multi-agent investigation workflow.","ADMIN")
 st.markdown("### Scenario configuration")
 with st.form("scenario"):
  name=st.text_input("Scenario name",value="Heating-zone temperature variation")
  asset=st.selectbox("Asset/process",["PVC Pipe Extrusion","Cooling / Sizing","Haul-off and Cutting","Inspection Station","Other"],index=0)
  issue=st.text_area("Problem statement",value="Visual recurrence of pipe surface variation near the heating zone; investigate operating guidance and historical maintenance evidence.")
  depth=st.slider("Solution depth",1,5,3)
  sections=st.multiselect("Solution structure",["Immediate containment","Likely causes","Evidence to collect","Troubleshooting sequence","Corrective actions","Preventive controls","Safety considerations","Verification criteria","Escalation / ownership"],default=["Immediate containment","Likely causes","Evidence to collect","Troubleshooting sequence","Corrective actions","Preventive controls","Verification criteria"])
  submit=st.form_submit_button("Run demo scenario",type="primary")
 if submit:
  st.session_state.demo_scenario={"scenario":name,"asset":asset,"problem":issue,"depth":depth,"sections":sections,"created_by":auth["username"]}
  st.session_state.agent_demo_started=True
  st.session_state.agent_demo_status={"Equipment Knowledge Agent":"Complete","Maintenance History Agent":"Complete","Root Cause Investigation Agent":"Running","Preventive Maintenance Agent":"Queued","Verification Agent":"Waiting"}
 scenario=st.session_state.get("demo_scenario")
 if scenario:
  st.divider()
  st.markdown("### Multi-Agent Investigation")
  st.caption(f"Scenario: **{scenario['scenario']}** · Asset: **{scenario['asset']}** · Demo workflow")
  agent_rows=[
   ("Equipment Knowledge Agent","Complete","Retrieved heating-zone operating guidance and troubleshooting passages.","check-circle"),
   ("Maintenance History Agent","Complete","Found two sample records related to heater-zone temperature variation.","check-circle"),
   ("Root Cause Investigation Agent","Running","Correlating visual recurrence with technical documents and history.","loader"),
   ("Preventive Maintenance Agent","Queued","Will prepare recommendations after RCA review.","clock"),
   ("Verification Agent","Waiting","Will compare evidence after maintenance completion.","shield-check"),
  ]
  for agent,status,detail,icon_name in agent_rows:
   color={"Complete":"#15803d","Running":"#2563eb","Queued":"#b45309","Waiting":"#64748b"}[status]
   st.markdown(f"""
   <div style="border:1px solid #dbe3ee;border-radius:12px;padding:15px 17px;margin:10px 0;background:#fff">
    <div style="display:flex;justify-content:space-between;gap:12px;align-items:center">
     <strong style="font-size:16px">{agent}</strong>
     <span style="font-weight:700;color:{color};white-space:nowrap">{status}</span>
    </div>
    <div style="color:#475569;margin-top:7px">{detail}</div>
   </div>
   """,unsafe_allow_html=True)
  st.markdown("### Draft solution structure")
  st.write(f"**Depth:** {scenario['depth']}/5")
  for i,section in enumerate(scenario["sections"],1):
   st.markdown(f"{i}. **{section}** — pending evidence-backed generation and review.")
  st.download_button("Export scenario JSON",json.dumps(scenario,indent=2),"scenario.json","application/json")
  if st.button("Save scenario"):
   fp=BASE/"scenarios.json";data=json.loads(fp.read_text()) if fp.exists() else [];data.append(scenario);fp.write_text(json.dumps(data,indent=2));st.success("Scenario saved.")
 st.info("Demo mode: agent statuses and sample retrieval summaries are illustrative UI states. No agent orchestration, document retrieval, RCA, or maintenance recommendation is executed in this tab yet.")
elif page=="Admin Review":
 head("Admin Review","Adjudicate user-submitted Accept / Override / Reject decisions.","ADMIN")
 q=queue();st.metric("Submissions",len(q))
 for item in q:
  with st.container(border=True):
   st.markdown(f"**{item['image']}** · {item['submitted_by']} ({item['designation']})")
   st.caption(f"{item['submitted_at']} · User selected: {item['choice']}")
   st.write(item["detections"])
   if item["status"]=="Pending Admin Review":
    dec=st.radio("Admin decision",["Confirm user choice","Change to Accept","Change to Override","Change to Reject"],key="d"+item["id"]);note=st.text_input("Admin rationale",key="n"+item["id"])
    if st.button("Record decision",key="b"+item["id"],type="primary"):
     item.update(status="Resolved",admin_decision=dec,admin_note=note,reviewed_by=auth["username"],reviewed_at=datetime.now().isoformat());saveq(q);st.rerun()
   else:st.success(f"Resolved · {item.get('admin_decision')} by {item.get('reviewed_by')}")
