"""Build an offline listening page from existing voice-clone comparison WAVs."""

import argparse
import json
from pathlib import Path
import re
import wave


PROFILES = {
    "mf": "v5-mf 従来版",
    "384fp": "w384 · FP16",
    "384int": "w384 · W8A16",
    "768fp": "w768 · FP16",
    "768int": "w768 · W8A16",
    "pdd2": "PDD2 · FP16",
    "pdd2int": "PDD2 · W8A16",
    "pdd4": "PDD4",
    "v5": "v5",
}
TEXTS = {
    "standard": "おはようございます。今日はいい天気ですね。",
    "hiss": "静かな図書室で、白いシャツの袖をそっと直した。",
    "long": "電車が到着するまで、あと少し時間があります。窓の外には、雪をかぶった山が見えました。",
}


def inventory(root):
    items = []
    pattern = re.compile(r"(mf|384fp|384int|768fp|768int|pdd2int|pdd2|pdd4|v5)-(s[0-9]+|none)-(standard|hiss|long)\.wav$")
    for device in ("mac", "duo"):
        for path in sorted((root / device).glob("*.wav")):
            match = pattern.fullmatch(path.name)
            if not match:
                continue
            with wave.open(str(path), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
                rate = audio.getframerate()
            items.append(dict(device=device, profile=match[1], speaker=match[2], sample=match[3],
                              path=path.relative_to(root).as_posix(), duration=duration, rate=rate))
    refs = {path.stem: path.relative_to(root).as_posix()
            for path in sorted((root / "refs").glob("s*.wav")) if re.fullmatch(r"s[0-9]+", path.stem)}
    return dict(items=items, refs=refs, profiles=PROFILES, texts=TEXTS)


HTML = r'''<!doctype html>
<html lang="ja"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,"><title>声とデコーダーの聴き比べ</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f1f3ee;color:#1c3831;font:15px/1.65 system-ui,sans-serif}main{max-width:900px;margin:auto;padding:44px 24px}header{border-bottom:1px solid #c9d5cb;padding-bottom:18px;display:flex;justify-content:space-between;align-items:center}header b{font-size:21px;letter-spacing:.06em}header span{color:#61796e;font-size:13px}h1{font-size:clamp(24px,4vw,36px);line-height:1.35;margin:28px 0 22px}section{background:#fff;border:1px solid #d5dfd5;border-radius:20px;padding:25px;box-shadow:0 8px 26px #18332e06}.selectors{display:flex;gap:12px;flex-wrap:wrap}label{display:flex;align-items:center;gap:8px;font-size:13px}select,button{font:inherit;color:inherit;border:1px solid #c5d4c9;border-radius:10px;background:white;padding:10px 13px;cursor:pointer}select:focus-visible,button:focus-visible,a:focus-visible,input:focus-visible{outline:3px solid #e6a854;outline-offset:3px}#text{font-size:20px;margin:24px 0;min-height:3.3em}#profiles{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}#profiles[data-count="2"]{grid-template-columns:repeat(2,1fr)}#profiles button{padding:14px 5px;line-height:1.4;font-size:14px;min-height:68px}button[aria-pressed=true],#play{background:#155f50;color:white;border-color:#155f50}button:hover{border-color:#155f50}button:disabled{opacity:.5;cursor:default}.transport{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:24px}#play{min-width:110px}.timeline{margin:18px 0 0}input[type=range]{width:100%;accent-color:#155f50;cursor:pointer}.time{display:flex;justify-content:space-between;color:#567163;font-size:13px;font-variant-numeric:tabular-nums}.secondary{display:flex;gap:15px;align-items:center;flex-wrap:wrap;border-top:1px solid #dbe3dc;margin-top:22px;padding-top:17px}.secondary a{color:#155f50;font-size:13px}#reference{margin-top:24px}#reference strong{font-size:14px;font-weight:550}#refaudio{display:block;width:100%;margin-top:8px;height:42px}footer{font-size:13px;color:#597165;padding:18px 5px}#error{color:#a53b2b;font-size:13px}#empty{padding:30px 0}small{display:block;font-size:11px;opacity:.78;margin-top:4px}@media(max-width:620px){main{padding:20px 13px}section{padding:18px 14px}header span{font-size:11px}#profiles{grid-template-columns:repeat(2,1fr)}#profiles button:first-child:nth-last-child(odd){grid-column:1/-1}#profiles button{min-height:55px}#text{font-size:17px}.selectors{gap:9px}select{max-width:200px;padding:8px}#play{min-width:90px}.transport button{padding:9px 11px}}
</style>
<main><header><b>irodori</b><span>ローカル音声比較</span></header><h1>声とデコーダーの聴き比べ</h1>
<section><div class="selectors"><label>端末<select id="device"><option value="mac">Mac</option><option value="duo">iPhone</option></select></label><label>参照<select id="speaker"></select></label><label>文<select id="sample"></select></label></div>
<p id="text"></p><div id="profiles" role="group" aria-label="比較するモデル"></div>
<div id="empty" hidden>この条件の音声はまだありません。</div>
<div class="transport"><button id="play" disabled>▶ 再生</button><button id="restart" disabled>先頭へ</button><label><input type="checkbox" id="loop">リピート</label></div>
<div class="timeline"><input id="seek" aria-label="再生位置" type="range" min="0" max="1000" value="0" disabled><div class="time"><span id="position">0.00 s</span><span id="duration"></span></div></div>
<div id="error" role="alert"></div>
<div class="secondary"><label><input type="checkbox" id="more">他のモデルも比較</label><label><input type="checkbox" id="blind">名前を隠す</label><button id="reveal" hidden>名前を表示</button><a id="save" download>WAV を保存</a></div>
<div id="reference" hidden><strong id="refname">参照音声</strong><audio id="refaudio" controls preload="metadata" aria-label="参照音声"></audio></div>
<audio id="audio" hidden preload="metadata"></audio></section>
<footer>PDD2 の FP16 と W8A16 は、名前を隠しても同じ位置で切り替えられます。v5-mf 同士も同じ位置から続きます。生成モデルを変える場合と v5-mf の匿名比較は先頭から再生します。音量は元の WAV のままです。音声や操作は外部に送信しません。</footer></main>
<script>
const data=__DATA__, $=id=>document.getElementById(id), audio=$('audio');
let selected='mf', current=null, order=[], revealed=false, ticket=0;
const labels={standard:'標準文',hiss:'サ行の多い文',long:'長文'};
const speakerLabel=x=>x==='none'?'参照なし':'参照 '+x.slice(1);
function options(el,values,names){const old=el.value;el.replaceChildren(...values.map(v=>{const o=document.createElement('option');o.value=v;o.textContent=names(v);return o}));if(values.includes(old))el.value=old}
function stop(){audio.pause();$('play').textContent='▶ 再生'}
function shuffle(a){for(let i=a.length-1;i>0;i--){const n=new Uint32Array(1);crypto.getRandomValues(n);const j=n[0]%(i+1);[a[i],a[j]]=[a[j],a[i]]}return a}
const pddPair=['pdd2','pdd2int'];
const otherModels=['pdd2','pdd2int','pdd4','v5'];
function available(){
  return data.items.filter(x=>x.device===$('device').value &&
    x.speaker===$('speaker').value && x.sample===$('sample').value);
}
function group(){
  const all=available();
  if($('more').checked)return all;
  if(pddPair.every(p=>all.some(x=>x.profile===p)))return all.filter(x=>pddPair.includes(x.profile));
  return all.filter(x=>!otherModels.includes(x.profile));
}
function keepPosition(next,hide){
  if(pddPair.includes(next)&&pddPair.includes(selected))return true;
  return !hide && [next,selected].every(p=>!otherModels.includes(p));
}
function buttons(){
  const hide=$('blind').checked&&!revealed;
  $('reveal').hidden=!hide;
  $('profiles').dataset.count=order.length;
  $('profiles').replaceChildren(...order.map((p,i)=>{
    const r=group().find(x=>x.profile===p),b=document.createElement('button');
    b.setAttribute('aria-pressed',selected===p);
    b.textContent=hide?String.fromCharCode(65+i):data.profiles[p];
    if(!hide){
      const small=document.createElement('small');
      small.textContent=(r.rate/1000)+' kHz';
      b.append(small);
    }
    b.onclick=()=>choose(p,keepPosition(p,hide));
    return b;
  }));
  $('save').hidden=hide||!current;
}
let blobUrl;
async function choose(profile,preserve){
  const wasPlaying=!audio.paused, at=preserve?audio.currentTime:0;
  stop();
  const id=++ticket;
  selected=profile;
  current=group().find(x=>x.profile===profile)||null;
  $('error').textContent='';
  buttons();
  for(const k of ['play','restart','seek'])$(k).disabled=!current;
  $('empty').hidden=!!current;
  if(blobUrl){URL.revokeObjectURL(blobUrl);blobUrl=null}
  audio.onloadedmetadata=null;
  audio.onerror=null;
  if(!current){
    audio.removeAttribute('src');
    audio.load();
    $('duration').textContent='';
    update();
    return;
  }
  $('save').href=current.path;
  $('save').download=current.path.split('/').pop();
  $('duration').textContent=current.duration.toFixed(2)+' s';
  const failed=()=>{
    if(id===ticket)$('error').textContent='音声を読み込めませんでした。WAV の保存場所を確認してください。';
  };
  try{
    let src=current.path;
    // Local HTTP servers may not support seeking via Range requests.
    if(location.protocol==='http:' || location.protocol==='https:'){
      const response=await fetch(src,{mode:'same-origin'});
      if(!response.ok)throw new Error('missing WAV');
      const blob=await response.blob();
      if(id!==ticket)return;
      src=blobUrl=URL.createObjectURL(blob);
    }
    audio.onerror=failed;
    audio.onloadedmetadata=async()=>{
      if(id!==ticket)return;
      audio.currentTime=Math.min(at,Math.max(0,audio.duration-.01));
      update();
      if(wasPlaying){
        try{await audio.play()}catch(e){if(id===ticket)$('error').textContent=e.message}
      }
    };
    audio.src=src;
    audio.load();
  }catch(e){failed()}
}
function context(){stop();ticket++;const ds=data.items.filter(x=>x.device===$('device').value);options($('speaker'),[...new Set(ds.map(x=>x.speaker))].sort((a,b)=>a==='none'?1:b==='none'?-1:a.localeCompare(b,undefined,{numeric:true})),speakerLabel);const ss=ds.filter(x=>x.speaker===$('speaker').value);options($('sample'),Object.keys(labels).filter(x=>ss.some(y=>y.sample===x)),x=>labels[x]);refresh()}
function refresh(){revealed=false;const g=group();order=Object.keys(data.profiles).filter(p=>g.some(x=>x.profile===p));if($('blind').checked){shuffle(order);selected=order[0]}if(!order.includes(selected))selected=order[0];$('text').textContent=data.texts[$('sample').value]||'';const ref=data.refs[$('speaker').value];$('refaudio').pause();$('reference').hidden=!ref;if(ref){$('refname').textContent=speakerLabel($('speaker').value)+' の音声';$('refaudio').src=ref}choose(selected,false)}
function update(){const t=audio.currentTime||0;$('position').textContent=t.toFixed(2)+' s';$('seek').value=current?1000*t/current.duration:0}
$('device').onchange=context;$('speaker').onchange=context;$('sample').onchange=refresh;
$('more').onchange=$('blind').onchange=()=>{stop();refresh()};$('reveal').onclick=()=>{revealed=true;buttons()};
$('play').onclick=async()=>{if(!audio.paused){stop();return}try{$('refaudio').pause();await audio.play()}catch(e){$('error').textContent=e.message}};
$('restart').onclick=()=>{audio.currentTime=0;update()};$('loop').onchange=()=>audio.loop=$('loop').checked;$('seek').oninput=()=>{if(current){audio.currentTime=$('seek').value*current.duration/1000;update()}};
audio.onplay=()=>{$('refaudio').pause();$('play').textContent='Ⅱ 停止'};audio.onpause=()=>{$('play').textContent='▶ 再生'};audio.ontimeupdate=update;audio.onended=()=>{$('play').textContent='▶ 再生'};$('refaudio').onplay=stop;context();
</script></html>'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if not args.directory.is_dir():
        parser.error("comparison directory does not exist")
    data = inventory(args.directory)
    encoded = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    output = args.directory / "listen.html"
    output.write_text(HTML.replace("__DATA__", encoded), encoding="utf-8")
    print(f"Built {output.name} with {len(data['items'])} WAVs and {len(data['refs'])} references")


if __name__ == "__main__":
    main()
