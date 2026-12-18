"""Builds the phone app (static site) from the same page the local server shows.
The page's api() is swapped for one that reads the nightly JSON files in data/. Output: site/ (index.html, manifest, icons)."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import app as A  # noqa: E402

SITE = Path(os.getenv("SITE_DIR", str(HERE.parent / "site")))

SHIM = r"""
const SD={};let IDX=null,IDXT=0,KEYP=null,ENC=null,PW=null;
function askPass(msg){return new Promise(res=>{
  $('app').innerHTML=`<section class="card sec" style="max-width:420px;margin:30px auto"><h2>כניסה</h2><p class="sub">${msg||'הנתונים מוצפנים. הקלד את הסיסמה פעם אחת, והיא תישמר בטלפון הזה.'}</p>
   <form id="pf"><input id="pw" type="password" autocomplete="current-password" style="width:100%;font-size:16px;padding:12px" placeholder="סיסמה"><button class="pri" style="margin-top:10px;width:100%;padding:12px">כניסה</button></form></section>`;
  $('pf').onsubmit=e=>{e.preventDefault();const v=$('pw').value;if(v)res(v)};$('pw').focus()})}
async function loadEnc(){  // salt + iterations of the current publication (each publication has a new salt)
  const r=await fetch('data/key.json',{cache:'no-cache'});if(!r.ok)throw new Error('key '+r.status);ENC=await r.json();KEYP=null}
async function getKey(){
  if(KEYP)return KEYP;
  if(!PW){try{PW=localStorage.pcpw||null}catch(e){}if(PW==='undefined'||PW==='null')PW=null}
  if(!PW)PW=await askPass();
  const base=await crypto.subtle.importKey('raw',new TextEncoder().encode(PW),'PBKDF2',false,['deriveKey']);
  KEYP=crypto.subtle.deriveKey({name:'PBKDF2',salt:Uint8Array.from(atob(ENC.salt),c=>c.charCodeAt(0)),iterations:ENC.iter,hash:'SHA-256'},base,{name:'AES-GCM',length:256},false,['decrypt']);
  return KEYP}
async function getJ(u){
  if(!ENC)await loadEnc();  // a network error throws here and is retried on the next call
  const bin=u.replace(/\.json$/,'.bin'),get=async()=>{const r=await fetch(bin,{cache:'no-cache'});if(!r.ok)throw new Error(r.status);return new Uint8Array(await r.arrayBuffer())};
  let b=await get(),plain=null,reread=false;
  for(let t=0;t<4&&!plain;t++){
    const k=await getKey();
    try{plain=await crypto.subtle.decrypt({name:'AES-GCM',iv:b.slice(0,12)},k,b.slice(12))}
    catch(e){KEYP=null;
      if(!reread){reread=true;await loadEnc();b=await get();continue}  // new publication since the key was made: not a wrong password
      PW=null;try{delete localStorage.pcpw}catch(_){}
      PW=await askPass('סיסמה שגויה, נסה שוב.')}}
  if(!plain)throw new Error('סיסמה שגויה');
  try{localStorage.pcpw=PW}catch(e){}
  const txt=await new Response(new Blob([plain]).stream().pipeThrough(new DecompressionStream('gzip'))).text();return JSON.parse(txt)}
const FRESH=6e5;  // data older than 10 minutes in memory is fetched again
async function getIdx(){
  if(!IDX||Date.now()-IDXT>FRESH){const d=await getJ('data/index.json');if(IDX&&d.updated!==IDX.updated)for(const k in SD)delete SD[k];IDX=d;IDXT=Date.now()}
  return IDX}
async function sumOf(sym){
  const o=SD[sym];if(o&&Date.now()-o._t<FRESH)return o;
  try{const d=await getJ('data/s/'+encodeURIComponent(sym)+'.json');d._t=Date.now();SD[sym]=d;return d}catch(e){if(o)return o;throw e}}
document.addEventListener('visibilitychange',()=>{if(document.hidden||!IDX||Date.now()-IDXT<FRESH)return;
  const u=IDX.updated;getIdx().then(d=>{if(d.updated!==u&&typeof load=='function')load()}).catch(()=>{})});
function sliceSum(d,days){
  const c=d.c,n=c.dates.length,last=new Date(c.dates[n-1]),from=new Date(last-days*864e5);
  let i0=c.dates.findIndex(x=>new Date(x)>=from);if(i0<0)i0=0;
  const cc={};for(const k in c)cc[k]=Array.isArray(c[k])&&c[k].length===n?c[k].slice(i0):c[k];
  const k7=Math.max(0,n-756);cc.hx=c.hx||{o:c.o.slice(k7),h:c.h.slice(k7),l:c.l.slice(k7),c:c.c.slice(k7)};  // the last 3 years, as on the computer, whatever the chart range
  if(cc.spy&&cc.c){const k0=cc.spy.findIndex((v,i)=>v!=null&&cc.c[i]!=null);if(k0>=0){const k=cc.c[k0]/cc.spy[k0];cc.spy=cc.spy.map(v=>v==null?null:Math.round(v*k*100)/100)}}
  return {a:d.a,b:d.b,c:cc,nw:d.nw,lean:d.lean,sp:d.sp};
}
function vprofJS(d,start,end,sym){
  const c=d.c,idx=c.dates.map((x,i)=>i).filter(i=>c.dates[i]>=start&&c.dates[i]<=end&&c.l[i]!=null&&c.h[i]!=null);
  if(idx.length<2)return {error:'טווח קצר מדי'};
  const B=40,lo=Math.min(...idx.map(i=>c.l[i])),hi=Math.max(...idx.map(i=>c.h[i]))+1e-9,step=(hi-lo)/B;
  const edges=[...Array(B+1)].map((_,k)=>lo+k*step),mid=edges.slice(0,-1).map((e,k)=>(e+edges[k+1])/2),buy=Array(B).fill(0),sell=Array(B).fill(0);
  let run=0;
  for(const i of idx){const l=c.l[i],h=c.h[i],cl=c.c[i],vol=c.v?(c.v[i]||0):0;
    let ks=[];for(let k=0;k<B;k++)if(edges[k+1]>l&&edges[k]<h)ks.push(k);
    if(!ks.length)ks=[Math.min(B-1,Math.max(0,Math.floor((cl-lo)/step)))];
    const w=vol/ks.length,clv=h<=l?0:((cl-l)-(h-cl))/(h-l);
    for(const k of ks){buy[k]+=w*(1+clv)/2;sell[k]+=w*(1-clv)/2}run+=vol*clv}
  const tot=buy.map((b,k)=>b+sell[k]),T=tot.reduce((a,b)=>a+b,0);let poc=tot.indexOf(Math.max(...tot)),a=poc,b=poc,acc=tot[poc];
  while(acc<0.7*T&&(a>0||b<B-1)){const up=b<B-1?tot[b+1]:-1,dn=a>0?tot[a-1]:-1;if(up>=dn){b++;acc+=tot[b]}else{a--;acc+=tot[a]}}
  const lastI=idx[idx.length-1],last=c.c[lastI],r2=x=>Math.round(x*100)/100,r4=x=>Math.round(x*1e4)/1e4;
  const pos=last>edges[b+1]?'מעל אזור הערך':(last<edges[a]?'מתחת לאזור הערך':'בתוך אזור הערך');
  const delta=buy.reduce((s,x)=>s+x,0)-sell.reduce((s,x)=>s+x,0);
  return {symbol:sym||S.sym,start:c.dates[idx[0]],end:c.dates[lastI],n:idx.length,levels:mid.map(r4),buy:buy.map(x=>Math.round(x/1e3)/1e3),sell:sell.map(x=>Math.round(x/1e3)/1e3),
    poc:r4(mid[poc]),poc_i:poc,vah:r4(edges[b+1]),val:r4(edges[a]),va:[a,b],last:r2(last),pos,dist_poc:Math.round((last/mid[poc]-1)*1000)/10,
    delta_ratio:T?Math.round(delta/T*1000)/10:0,cum_delta:Math.round(run/1e4)/100,ret:Math.round((last/c.c[idx[0]]-1)*1000)/10,hi:r2(hi),lo:r2(lo),est:false};
}
function showStale(){try{
  if(!IDX||document.getElementById('stale'))return;
  const m=String(IDX.updated).match(/(\d{4})-(\d\d)-(\d\d) (\d\d):(\d\d)/);if(!m)return;
  const nyNow=new Date(new Date().toLocaleString('en-US',{timeZone:'America/New_York'})),then=new Date(+m[1],m[2]-1,+m[3],+m[4],+m[5]);
  const h=(nyNow-then)/36e5,lim=[0,1].includes(nyNow.getDay())||(nyNow.getDay()==6)?80:45;
  if(h<lim)return;
  const d=document.createElement('div');d.id='stale';d.className='caution';d.style.margin='8px 12px';
  d.textContent=`שים לב: הנתונים לא עודכנו כבר ${Math.round(h)} שעות. ייתכן שהעדכון האוטומטי ב-GitHub נכשל.`;
  document.querySelector('.titlebar').before(d)}catch(e){}}
async function api(path){try{
  const u=new URL(path,location.href),q=u.searchParams,sym=(q.get('symbol')||'').toUpperCase().replace(/[^A-Z0-9.\-]/g,''),p=u.pathname;
  if(p.endsWith('/api/summary')){let d;try{d=await sumOf(sym)}catch(e){return {error:`${sym} לא נמצאת באפליקציה. אפשר לבחור מניה מהלשונית "כל המניות", או להוסיף אותה לקובץ watchlist.txt ב-GitHub (היא תופיע אחרי העדכון הבא).`}}
    try{await getIdx()}catch(e){}showStale();
    return sliceSum(d,+q.get('days')||365)}
  if(p.endsWith('/api/long')){try{const d=await sumOf(sym);return d.b||{error:'אין נתוני טווח ארוך'}}catch(e){return {error:`${sym} לא זמין באפליקציה.`}}}
  if(p.endsWith('/api/leanlog'))return await getJ('data/leanlog.json');
  if(p.endsWith('/api/calib')){try{return await getJ('data/calib.json')}catch(e){return {error:'אין נתוני כיול עדיין'}}}
  if(p.endsWith('/api/vprofile'))return vprofJS(await sumOf(sym),q.get('start'),q.get('end'),sym);
  return {error:'לא זמין באפליקציה'}
}catch(e){return {error:'אין חיבור לאינטרנט'}}}
(function(){try{
  if(matchMedia('(display-mode: standalone)').matches||navigator.standalone||localStorage.pcinst||!matchMedia('(max-width:700px)').matches)return;
  const ios=/iPhone|iPad|iPod/.test(navigator.userAgent),d=document.createElement('div');
  d.className='mut';d.style.cssText='margin:4px 12px;display:flex;gap:6px;align-items:center;justify-content:space-between;font-size:12.5px;border-bottom:1px solid var(--bd);padding-bottom:2px';
  d.innerHTML=`<span>📲 להתקנה: ${ios?'שיתוף ← "הוסף למסך הבית"':'⋮ ← "הוספה למסך הבית"'}</span><button id="instx" aria-label="סגור" style="min-width:44px;min-height:44px;background:none;border:0;color:inherit;font-size:18px;padding:0">✕</button>`;
  document.querySelector('.titlebar').before(d);$('instx').onclick=()=>{d.remove();try{localStorage.pcinst=1}catch(e){}}
}catch(e){}})();
function unusualHTML(rows,safe){
  if(!rows.some(r=>r.z1!=null))return '';
  const chip=(r,txt,cls)=>`<span class="${cls||''}" style="cursor:pointer;display:inline-block;margin:3px 3px;padding:4px 10px;border:1px solid var(--bd2);border-radius:999px;white-space:nowrap" onclick="S.sym='${safe(r.sym)}';setTab('sum')"><b>${safe(r.sym)}</b> ${N(txt)}</span>`;
  const grp=(title,hint,list)=>`<div style="margin:10px 0"><b>${title}</b> <span class="mut">(${list.length})</span><div class="mut" style="font-size:12.5px">${hint}</div><div style="margin-top:4px">${list.length?list.join(''):'<span class="mut">אין היום</span>'}</div></div>`;
  // the stock's usual daily volatility is recovered from z1 (= today's log move / that volatility); the move beyond the
  // market (stock - SPY) is measured in it, so a day when everything rises with the market is not "unusual"
  const spy=rows.find(r=>r.sym=='SPY'),ms=spy&&spy.chg!=null?Math.log(1+spy.chg/100):null;
  const zx=r=>{if(r.sym=='SPY')return r.z1;if(r.zr!=null)return r.zr;  // residual z from stock_prob when published
  if(r.z1==null||r.chg==null||Math.abs(r.z1)<0.5)return null;const l=Math.log(1+r.chg/100),v=l/r.z1;return v>0?(ms==null||r.sym=='SPY'?r.z1:(l-(r.beta!=null?r.beta:1)*ms)/v):null};  // beta from the index when published, else 1
  const mv=rows.filter(r=>r.sym!='SPY').map(r=>({r,z:zx(r)})).filter(o=>o.z!=null&&Math.abs(o.z)>=2.5).sort((a,b)=>Math.abs(b.z)-Math.abs(a.z)).map(({r,z})=>{const d=ms!=null&&r.sym!='SPY'?r.chg-(r.beta!=null?r.beta:1)*spy.chg:null;return chip(r,sg(r.chg)+f(r.chg,1)+'%'+(d!=null?' ('+sg(d)+f(d,1)+' מול השוק)':''),z>=0?'up':'dn')});
  const vs=rows.filter(r=>r.vr!=null&&r.vr>=1.5).sort((a,b)=>b.vr-a.vr).map(r=>chip(r,'×'+f(r.vr,1)));
  const hi=rows.filter(r=>r.pos52!=null&&r.pos52>=0.98).map(r=>chip(r,'ליד השיא','up')),lo=rows.filter(r=>r.pos52!=null&&r.pos52<=0.02).map(r=>chip(r,'ליד השפל','dn'));
  const er=rows.filter(r=>r.earn).map(r=>chip(r,'דוח'));
  return `<section class="card sec"><h2>מה חריג היום</h2><p class="sub">מניות שזזו היום חריג ביחס לרגיל שלהן ולשוק, כדי לדעת איפה להסתכל. <b>תיאור של היום בלבד</b>: לא תחזית, ולא סימן לקנייה או למכירה.</p>
   ${spy&&spy.chg!=null?`<div class="mut">השוק (SPY) היום: <b class="${spy.chg>=0?'up':'dn'}">${N(sg(spy.chg)+f(spy.chg,2)+'%')}</b></div>`:''}
   ${grp('דוח רבעוני ב-7 ימי המסחר הקרובים','התנודה סביב דוח גדולה בדרך כלל מהרגיל',er)}
   ${grp('תנועה חריגה היום','המניה זזה 2.5 סטיות תקן ומעלה מעבר לתנועת השוק, ביחס לתנודתיות הרגילה שלה. יום שבו הכל עולה עם השוק לא נחשב חריג',mv)}
   ${grp('קפיצת תנודתיות','התנודתיות האחרונה פי 1.5 ומעלה מהרגיל שלה בשנה האחרונה',vs)}
   ${grp('בקצה הטווח של 52 שבועות','ב-2% העליונים או התחתונים של הטווח בין השפל לשיא של השנה האחרונה (לפי מחירי סגירה)',hi.concat(lo))}</section>`;
}
function favList(){try{return JSON.parse(localStorage.favs||'[]').filter(x=>/^[A-Z0-9.\-]{1,8}$/.test(x))}catch(e){return []}}
function drawChips(){const L=favList(),DEF=['AAPL','NVDA','TSLA','MSFT','AMZN','META','SPY','QQQ'];$('chips').innerHTML=[...L,...DEF.filter(x=>!L.includes(x))].slice(0,12).map(s=>`<button onclick="S.sym='${s}';load()">${s}</button>`).join('')}
function toggleFav(sym,ev){if(ev)ev.stopPropagation();let L=favList();L=L.includes(sym)?L.filter(x=>x!==sym):[sym,...L].slice(0,30);try{localStorage.favs=JSON.stringify(L)}catch(e){}
  drawChips();if(S.tab=='list'){const y=scrollY;loadList().then(()=>scrollTo(0,y))}else{const b=$('favb');if(b)b.outerHTML=favStar()}}
function favStar(){const on=favList().includes(S.sym);return `<button id="favb" class="favb${on?' on':''}" aria-label="${on?'הסר ממועדפים':'הוסף למועדפים'}" onclick="toggleFav(S.sym,event)">${on?'★':'☆'}</button>`}
function spark(a){if(!a||a.length<2)return '';const w=44,h=22,lo=Math.min(...a),hi=Math.max(...a),r=hi-lo||1;
  const pts=a.map((v,i)=>`${(i/(a.length-1)*w).toFixed(1)},${(h-2-(v-lo)/r*(h-4)).toFixed(1)}`).join(' ');
  return `<svg width="${w}" height="${h}" viewBox="0 0 ${w} ${h}" style="display:block"><polyline points="${pts}" fill="none" stroke="${a[a.length-1]>=a[0]?'#34d37a':'#ff6b6b'}" stroke-width="1.5"/></svg>`}
let LF='',LK='all';
function setLK(k){LK=k;const y=scrollY;loadList().then(()=>scrollTo(0,y))}
async function loadList(){
  try{await getIdx()}catch(e){if(!IDX){fail('אין חיבור לאינטרנט');return}}
  const col=k=>k.includes('קנייה')?'up':(k.includes('מכירה')?'dn':''),
    short=k=>k.replace('נטייה חזקה למכירה','מכירה חזקה').replace('נטייה חזקה לקנייה','קנייה חזקה').replace('נטייה למכירה','מכירה').replace('נטייה לקנייה','קנייה'),
    safe=x=>String(x).replace(/[^A-Z0-9.\-]/gi,'');
  const favs=favList(),
    tbl=rows=>`<table class="ltab"><tr><th>מניה</th><th>מחיר · היום</th><th>40 יום</th><th>נטייה · ציון</th></tr>
     ${rows.map(r=>`<tr style="cursor:pointer" onclick="S.sym='${safe(r.sym)}';setTab('sum')"><td style="white-space:nowrap"><button class="favb${favs.includes(r.sym)?' on':''}" onclick="toggleFav('${safe(r.sym)}',event)" aria-label="מועדף">${favs.includes(r.sym)?'★':'☆'}</button><b>${safe(r.sym)}</b>${r.earn?' ⚠':''}</td>
       <td>${N('$'+f(r.price,2))}<br><span class="${r.chg>=0?'up':'dn'}" style="white-space:nowrap">${N(sg(r.chg)+f(r.chg,1)+'%')}</span></td>
       <td>${spark(r.spark)}</td><td class="${col(r.line)}" style="white-space:nowrap">${short(r.line)}<br><b>${N(sg(r.score)+f(r.score*100,0))}</b></td></tr>`).join('')||'<tr><td colspan="4" class="mut">לא נמצאו מניות</td></tr>'}</table>`,
    KF={all:['הכל',r=>true],buy:['נוטות לקנייה',r=>r.score>=0.2],sell:['נוטות למכירה',r=>r.score<=-0.2],fav:['★',r=>favList().includes(r.sym)],earn:['דוח קרוב',r=>r.earn]},
    rowsF=()=>{const q=LF.trim().toUpperCase(),k=(KF[LK]||KF.all)[1];return IDX.rows.filter(r=>k(r)&&(!q||r.sym.includes(q)||String(r.sector||'').toUpperCase().includes(q)))};
  $('app').innerHTML=`<section class="card sec"><h2>כל המניות לפי הציון</h2>
   <input id="lf" type="search" value="${LF.replace(/[^A-Za-z0-9 .\-֐-׿]/g,'')}" placeholder="חיפוש מניה או סקטור" autocomplete="off" style="width:100%;box-sizing:border-box;font-size:16px;text-transform:none;margin:4px 0 10px">
   ${favs.length?`<h3 style="margin:6px 0">★ המועדפים שלי</h3>${tbl(IDX.rows.filter(r=>favs.includes(r.sym)))}${(dead=>dead.length?`<div class="mut" style="margin:6px 0">כבר לא ברשימה: ${dead.map(s=>`<button class="favb on" onclick="toggleFav('${s}',event)" aria-label="הסר ממועדפים">★</button>${s}`).join(' ')} (הקש על הכוכב להסרה)</div>`:'')(favs.filter(s=>!IDX.rows.some(r=>r.sym==s)))}<h3 style="margin:16px 0 6px">כל המניות</h3>`:''}
   <div class="pills" role="group" aria-label="סינון">${Object.entries(KF).map(([k,[l,fn]])=>`<button class="${LK==k?'on':''}" aria-pressed="${LK==k}" onclick="setLK('${k}')">${l} <span class="mut">${IDX.rows.filter(fn).length}</span></button>`).join('')}</div>
   <div id="lrows">${tbl(rowsF())}</div>
   <div class="caution" style="margin-top:10px">⚠ = דוח רבעוני משוער בשבוע הקרוב. "קנייה" = ציון ‎+20 ומעלה, "מכירה" = ‎-20 ומטה. הנתונים מתעדכנים כל שעה בזמן המסחר ואחרי הסגירה. הציון לפי הספר, לא הוכח סטטיסטית, ואינו ייעוץ השקעות.</div></section>`+unusualHTML(IDX.rows,safe);
  $('st').textContent='נתונים נכונים ל־'+IDX.updated;showStale();
  if($('tk'))$('tk').innerHTML=`כל המניות<span>${N(IDX.rows.length)} מניות · לחץ על שורה לפירוט</span>`;
  $('lf').oninput=e=>{LF=e.target.value;$('lrows').innerHTML=tbl(rowsF())};
}
"""


def build_html():
    s = A.PAGE
    i = s.index("async function api(path)")
    j = s.index("\n", i)
    s = s[:i] + SHIM + s[j:]
    old_tabs = "[['sum','תמונה כוללת'],['short','טווח קצר · ימים'],['scan','סורק יומי'],['long','טווח ארוך · חודשים'],['live','מעקב חי על הציון'],['about','על המערכת ובדיקות']]"
    assert old_tabs in s
    s = s.replace(old_tabs, "[['sum','סיכום'],['list','כל המניות'],['long','טווח ארוך'],['live','מעקב חי'],['about','מידע']]")
    a = "  if(S.tab=='sum'){await loadSum();return}"
    assert a in s
    s = s.replace(a, "  if(!['sum','list','long','live','about'].includes(S.tab))S.tab='sum';\n  if(S.tab=='list'){await loadList();return}\n" + a)
    # favorites: quick buttons = my favorites, star next to the symbol
    a = "$('chips').innerHTML=['AAPL','NVDA','TSLA','MSFT','AMZN','META','SPY','QQQ'].map(s=>`<button onclick=\"S.sym='${s}';load()\">${s}</button>`).join('');"
    assert a in s, "chips line"
    s = s.replace(a, "drawChips();")
    a = "$('tk').innerHTML=`${S.sym}<span>${N('$'+f(c.price,2))} · <b class"
    assert s.count(a) == 1, "tk line"
    s = s.replace(a, "$('tk').innerHTML=`${favStar()}${S.sym}<span>${N('$'+f(c.price,2))} · <b class")
    s = s.replace("</style></head>", ".favb{background:none;border:0;color:var(--mu);font-size:20px;line-height:1;padding:4px 6px;min-width:34px;min-height:34px;cursor:pointer}.favb.on{color:#f5b942}"
                  ".ltab{width:100%}.ltab td{vertical-align:middle}.ltab td,.ltab th{padding:7px 2px}.pills{display:flex;gap:6px;overflow-x:auto;margin:0 0 10px;padding-bottom:2px;scrollbar-width:none}.pills button{flex:0 0 auto;border:1px solid var(--bd2);border-radius:999px;background:transparent;color:var(--tx);padding:8px 14px;min-height:40px;font-size:13.5px;white-space:nowrap}.pills button.on{background:var(--b);border-color:transparent;color:#04101f;font-weight:700}.pills button.on .mut{color:#04101f;opacity:.75}.ltab .favb{min-width:44px!important;min-height:44px;padding:2px}.ltab th{font-size:12px}@media(max-width:420px){.ltab{font-size:13px}}\n</style></head>", 1)
    a = '<meta name="viewport" content="width=device-width,initial-scale=1">'
    assert a in s
    s = s.replace(a, a + '\n<link rel="manifest" href="manifest.json"><link rel="apple-touch-icon" href="icon-192.png">'
                  '<meta name="apple-mobile-web-app-capable" content="yes"><meta name="mobile-web-app-capable" content="yes">'
                  '<meta name="apple-mobile-web-app-title" content="מכ״ם"><meta name="theme-color" content="#0b111a">')
    s = s.replace("מתרענן כל דקה", "מתעדכן כמה פעמים ביום")
    s = s.replace("</style></head>", "@media(max-width:700px){.top{position:static;padding:8px 12px}}\n</style></head>", 1)
    return s


def icons():
    from PIL import Image, ImageDraw
    for n in (192, 512):
        im = Image.new("RGB", (n, n), "#0b111a")
        d = ImageDraw.Draw(im)
        w = n // 9
        bars = [(0.18, 0.55), (0.36, 0.40), (0.54, 0.62), (0.72, 0.28)]
        for k, (x, top) in enumerate(bars):
            col = "#34d37a" if k != 2 else "#ff6b6b"
            d.rounded_rectangle([x * n, top * n, x * n + w, 0.82 * n], radius=w // 3, fill=col)
        d.line([(0.14 * n, 0.5 * n), (0.38 * n, 0.33 * n), (0.58 * n, 0.45 * n), (0.86 * n, 0.18 * n)], fill="#5aa2ff", width=max(3, n // 40))
        im.save(SITE / f"icon-{n}.png")


def encrypt_data():
    """If APP_PASSWORD is set: gzip + AES-GCM every data/*.json into .bin (the site repo is public, the data is not)."""
    pw = (os.getenv("APP_PASSWORD") or "").strip()
    d = SITE / "data"
    files = [f for f in d.rglob("*.json") if f.name != "key.json"] if d.exists() else []
    if not pw or not files:  # nothing new to encrypt (never re-salt over existing .bin files)
        return
    import base64
    import gzip
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    salt, it = os.urandom(16), 600000  # OWASP 2023 figure for PBKDF2-SHA256
    key = PBKDF2HMAC(algorithm=hashes.SHA256(), length=32, salt=salt, iterations=it).derive(pw.encode())
    aes = AESGCM(key)
    n = 0
    for f in files:
        nonce = os.urandom(12)
        f.with_suffix(".bin").write_bytes(nonce + aes.encrypt(nonce, gzip.compress(f.read_bytes()), None))
        f.unlink()
        n += 1
    (d / "key.json").write_text(json.dumps({"salt": base64.b64encode(salt).decode(), "iter": it}))
    print("encrypted", n, "files")


def main():
    SITE.mkdir(parents=True, exist_ok=True)
    (SITE / "index.html").write_text(build_html(), encoding="utf-8")
    (SITE / "manifest.json").write_text(json.dumps({
        "name": "מכ״ם הסתברות", "short_name": "מכ״ם", "start_url": ".", "display": "standalone", "dir": "rtl", "lang": "he",
        "background_color": "#0b111a", "theme_color": "#0b111a",
        "icons": [{"src": "icon-192.png", "sizes": "192x192", "type": "image/png"},
                  {"src": "icon-512.png", "sizes": "512x512", "type": "image/png"}]}, ensure_ascii=False), encoding="utf-8")
    (SITE / ".nojekyll").write_text("")
    icons()
    encrypt_data()
    print("site built:", SITE)


if __name__ == "__main__":
    main()
