"""Build an offline, read-only walkthrough of the dev search logs."""

import argparse
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def compact(row):
    state = row["current"]
    fn, fp = state["fn"], state["fp"]
    choices = row.get("request", {}).get("options", {})
    scores = row.get("response", {}).get("logits", {})
    return dict(
        best=state["metrics"], trial=row["candidate"] and row["candidate"]["metrics"],
        missed=[fn["total"], *[fn["by_size"][k] for k in ("small", "medium", "large")],
                fn["crowded"], fn["near_miss_count"]], top=fn["top_classes"][:3],
        false=[fp[k] for k in ("total", "background", "duplicate", "class_confusion", "localization")],
        options=[[k, v["edit"], round(scores[k], 3) if k in scores else None] for k, v in choices.items()],
        choice=row.get("choice"), ops=row.get("ops"), temp=row["temperature"],
        memory=len(row.get("request", {}).get("history", [])),
        ok=row["accepted"], delta=row["delta"], cost=row["cost"],
        before=row["harness_before"][:12], after=row["harness_after"][:12],
    )


def render(run):
    data = {}
    for group in read(run / "manifest.json")["groups"]:
        for folder in sorted((run / group).glob("seed*")):
            rows = sorted((read(p) for p in folder.glob("iter*.json")), key=lambda r: r["iteration"])
            if [r["iteration"] for r in rows] != list(range(len(rows))):
                raise ValueError(f"Non-contiguous log in {folder}")
            if rows:
                data.setdefault(group, {})[folder.name] = [compact(r) for r in rows]
    if not data:
        raise ValueError("No iteration logs found")
    packed = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return PAGE.replace("__ROWS__", packed.replace("<", r"\u003c"))


PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>目标检测 · RSI 迭代回放</title>
<style>
*{box-sizing:border-box}body{margin:0 auto;padding:24px 4%;max-width:1120px;background:#f3f6f7;color:#173247;
font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums;accent-color:#007365}
h1,h2,p,pre{margin:0}h1{font-size:clamp(22px,4vw,30px)}h2{font-size:17px}p{margin:6px 0}
small,.note{color:#52667a;font-size:13px}strong,.ok{color:#007365}.no{color:#a14512}
header,nav,.line{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}
section{min-width:0;background:white;border:1px solid #d7e1e5;border-radius:10px;padding:16px 20px}
section,main{margin-top:14px}main{display:grid;grid-template-columns:1fr 1fr;gap:14px}main section{margin:0}
button,select{font:inherit;color:inherit;border:1px solid #bdcdd3;border-radius:6px;background:white;padding:5px 10px;cursor:pointer}
button:disabled{opacity:.4;cursor:default}button:hover:enabled{background:#e0f1ed}
svg{width:100%;height:218px;display:block;cursor:crosshair}text{fill:#52667a;font-size:12px}
input[type=range]{flex:1;min-width:50px;cursor:pointer}table{width:100%;border-collapse:collapse;font-size:14px}
th,td{text-align:right;border-bottom:1px solid #e3ebee;padding:4px 0}th:first-child,td:first-child{text-align:left}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:13px;background:#f3f6f7;padding:10px;border-radius:5px}
summary{cursor:pointer;color:#03685c;margin:8px 0}#opts{font-size:13px;overflow-wrap:anywhere}
@media(max-width:720px){main{grid-template-columns:1fr}section{padding:12px}body{padding:14px 3%}button{padding:4px 7px}}
</style>
<header><div><small>COCO dev　/　冻结 YOLOv8n</small><h1>目标检测 · RSI 迭代回放</h1></div>
<nav><select id="group" aria-label="实验组"></select><select id="seed" aria-label="随机种子"></select></nav></header>
<section>
<div class="line"><h2>mAP@0.50–0.95　<small>百分制</small></h2><span id="summary"></span></div>
<div class="line note"><span><b class="ok">━ 保留配置</b>　<b class="no">○ 回滚候选</b>　点击图中轮次查看决策</span>
<label><input type="checkbox" id="zoom"> 只看保留配置</label></div>
<svg id="plot" role="img" aria-label="各轮保留分数和被拒绝的候选分数"></svg>
<nav><button id="prev">上一轮</button><input id="step" type="range" min="0" aria-label="轮次">
<b id="round"></b><button id="next">下一轮</button></nav>
</section>
<main>
<section><h2>提案前的错误统计</h2><p class="note" id="source"></p>
<p id="fn"></p><p id="fp"></p><pre id="patch"></pre>
<details id="menu"><summary id="count"></summary><div id="opts"></div></details></section>
<section><div class="line"><h2>验证与选择</h2><b id="status" aria-live="polite"></b></div>
<p class="note">仅当候选 mAP 严格提高时接受，按未舍入值判定。</p>
<table><thead><tr><th>指标</th><th>提案前</th><th>候选</th><th>保留</th></tr></thead><tbody id="scores"></tbody></table>
<p class="note" id="hash"></p><p class="note" id="cost"></p></section>
</main>
<script>
const data=__ROWS__, $=id=>document.getElementById(id);
const names={full:"完整反馈",no_feedback:"无错误签名",random:"随机搜索",no_memory:"无历史记忆",
  imgsz:"仅分辨率",tta:"仅 TTA",nms:"仅 NMS 与框数",rules:"仅过滤规则"};
const group=$("group"), seed=$("seed"), step=$("step"), plot=$("plot");
const pct=(n,d=3)=>(100*n).toFixed(d), delta=n=>(n>0?"+":"")+pct(n,5);
let rows, last;
function loadGroup(){
  seed.replaceChildren(...Object.keys(data[group.value]).map(k=>new Option(k,k)));
  loadSeed();
}
function loadSeed(){
  rows=data[group.value][seed.value]; last=rows.length-1; step.max=last;
  const a=rows[0].best.mAP50_95,b=rows[last].best.mAP50_95;
  $("summary").textContent=pct(a)+" → "+pct(b)+"  ("+delta(b-a)+" 点)　接受 "+rows.filter(r=>r.ok).length+" / "+last+" 轮";
  const first=rows.findIndex(r=>r.ok);
  show(first<0?Math.min(last,1):first);
}
function draw(){
  const n=+step.value,w=plot.clientWidth-58,x=i=>48+w*i/Math.max(last,1),zoom=$("zoom").checked;
  const best=rows.map(r=>r.best.mAP50_95), trials=rows.map(r=>(r.trial||r.best).mAP50_95);
  const lo=Math.min(...(zoom?best:trials)),hi=Math.max(...best),span=Math.max(.001,hi-lo);
  const y=v=>103-166*(v-(hi+lo)/2)/span;
  let html="";
  function line(a,b,c,d,color){html+='<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+color+'"/>'}
  function label(a,b,t){html+='<text x="'+a+'" y="'+b+'" text-anchor="middle">'+t+'</text>'}
  function dot(i,v,color,fill,r){html+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="'+r+'" fill="'+fill+'" stroke="'+color+'" stroke-width="2"/>'}
  for(let j=-2;j<=2;j++){
    const v=(hi+lo)/2+j*span/4;
    line(48,y(v),w+48,y(v),"#dbe4e8"); label(21,y(v)+4,pct(v,span<.005?3:2));
  }
  line(x(n),7,x(n),192,"#46607a");
  html+='<polyline points="'+best.map((v,i)=>x(i)+","+y(v)).join(" ")+'" fill="none" stroke="#007365" stroke-width="3"/>';
  rows.forEach((r,i)=>{
    if(i===last||i%Math.ceil(last*29/w)===0&&x(last)-x(i)>22) label(x(i),210,i);
    dot(i,best[i],"#007365",i===n?"#007365":"white",i===n?5:3);
    if(!zoom&&i&&!r.ok)dot(i,trials[i],"#b24c12",i===n?"#b24c12":"white",i===n?5:3);
  });
  plot.innerHTML=html;
}
function show(n){
  step.value=n; $("round").textContent=n+" / "+last; $("prev").disabled=!n; $("next").disabled=n===last;
  const r=rows[n], p=rows[Math.max(0,n-1)], g=group.value, f=p.missed, a=p.false;
  $("source").textContent=!n?"初始配置 v0 的诊断":g==="random"?"随机提案不读取诊断，使用 "+r.memory+" 轮历史筛选选项。":
    (g==="no_feedback"?"模型收到汇总分数，未收到错误统计。":"模型收到汇总分数和错误统计。")+"历史 "+r.memory+" 轮，温度 "+r.temp;
  $("fn").textContent="漏检 "+f[0]+" 个，小、中、大目标分别为 "+f.slice(1,4).join(" / ")+"。拥挤图像中漏检 "+f[4]+" 个，近失 "+f[5]+" 个。"+
    (p.top.length?"常见类别有 "+p.top.map(t=>t.join(" × ")).join("、")+"。":"");
  $("fp").textContent="误检 "+a[0]+" 个，其中背景 "+a[1]+"、重复 "+a[2]+"、类别混淆 "+a[3]+"、定位偏差 "+a[4]+"。";
  $("patch").textContent=n?"选项 "+r.choice+"  "+JSON.stringify(r.ops):"v0 · 初始评测";
  $("menu").hidden=!n; $("count").textContent=r.options.length+" 项合法操作"+(g==="random"?"":"与模型评分（logit）");
  $("opts").replaceChildren(...r.options.map(([key,edit,score])=>{
    const el=document.createElement(key===r.choice?"strong":"div");
    el.style.display="block"; el.textContent=key+"  "+edit+(score==null?"":" · "+score); return el;
  }));
  $("status").className=!n?"":r.ok?"ok":"no";
  $("status").textContent=n?(r.ok?"接受":"回滚")+"　"+delta(r.delta)+" 点":"初始配置";
  const metrics={mAP50_95:"mAP",mAP50:"AP50",AP_small:"AP 小",AP_medium:"AP 中",AP_large:"AP 大",F1_op:"F1@op"};
  $("scores").innerHTML=Object.entries(metrics).map(([k,name])=>"<tr><td>"+name+"</td>"+
    [n?p.best:null,r.trial,r.best].map(s=>"<td>"+(s&&s[k]>=0?pct(s[k]):"—")+"</td>").join("")+"</tr>").join("");
  $("hash").textContent="配置摘要　"+r.before+" → "+r.after;
  $("cost").textContent="本轮逻辑前向 "+r.cost.logical+" 次，实际执行 "+r.cost.actual+" 次。"+
    (r.cost.cache_hit?"复用相同配置的评测结果。":!r.cost.actual?"复用已缓存的预测框。":"");
  draw();
}
plot.onclick=e=>show(Math.min(last,Math.max(0,Math.round(last*(e.clientX-plot.getBoundingClientRect().left-48)/(plot.clientWidth-58)))));
step.oninput=()=>show(+step.value); $("prev").onclick=()=>show(+step.value-1); $("next").onclick=()=>show(+step.value+1);
$("zoom").onchange=window.onresize=draw; group.onchange=loadGroup; seed.onchange=loadSeed;
for(const g of Object.keys(data))group.add(new Option(names[g]||g,g));
loadGroup();
</script></html>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/main"))
    run = parser.parse_args().run
    html = render(run)
    output = run / "results" / "explorer.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
