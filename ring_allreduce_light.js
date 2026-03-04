const COLORS = ['#4AEED0','#7B9FFF','#E08FF7','#FFC92C'];
const SOURCE_NAMES = ['A','B','C','D'];
const SHARD_NAMES = ['分片0','分片1','分片2','分片3'];
const GRID_OFF = [
  {x:-24,y:-18},
  {x:24,y:-18},
  {x:-24,y:18},
  {x:24,y:18},
];
const POS = {
  x:[88,236,384,532],
  srcY:120,
  gpuY:280,
  aggY:400,
  resY:540,
};

function srcCellPos(src, shard){
  const off=GRID_OFF[shard];
  return {x:POS.x[src]+off.x,y:POS.srcY+off.y};
}
function gpuPos(idx){return {x:POS.x[idx],y:POS.gpuY};}
function aggPos(idx){return {x:POS.x[idx],y:POS.aggY};}
function resultCellPos(gpu, shard){
  const off=GRID_OFF[shard];
  return {x:POS.x[gpu]+off.x,y:POS.resY+off.y};
}

function buildSourceToGpuPackets(){
  const pkts=[];
  for(let src=0;src<4;src++){
    for(let shard=0;shard<4;shard++){
      pkts.push({
        from:{kind:'src',idx:src,shard},
        to:{kind:'gpu',idx:shard},
        c:shard,
        l:`${SOURCE_NAMES[src]}${shard}`,
      });
    }
  }
  return pkts;
}

function buildGpuToAggPackets(){
  return [0,1,2,3].map(i=>({
    from:{kind:'gpu',idx:i},
    to:{kind:'agg',idx:i},
    c:i,
    l:`R${i}`,
  }));
}

function buildAggToResultPackets(){
  const pkts=[];
  for(let shard=0;shard<4;shard++){
    for(let gpu=0;gpu<4;gpu++){
      if(gpu===shard)continue;
      pkts.push({
        from:{kind:'agg',idx:shard},
        to:{kind:'res',idx:gpu,shard},
        c:shard,
        l:`R${shard}`,
      });
    }
  }
  return pkts;
}

const PACKETS_SOURCE_TO_GPU = buildSourceToGpuPackets();
const PACKETS_GPU_TO_AGG = buildGpuToAggPackets();
const PACKETS_AGG_TO_RESULT = buildAggToResultPackets();

const SOURCE_LINKS = [];
for(let src=0;src<4;src++){
  for(let shard=0;shard<4;shard++){
    SOURCE_LINKS.push({
      from:srcCellPos(src,shard),
      to:gpuPos(shard),
      c:shard,
    });
  }
}

const GATHER_LINKS = [];
for(let shard=0;shard<4;shard++){
  for(let gpu=0;gpu<4;gpu++){
    GATHER_LINKS.push({
      from:aggPos(shard),
      to:resultCellPos(gpu,shard),
      c:shard,
    });
  }
}

const STEPS = [
  {num:0,title:'阶段 1/3：Partition 切分输入分片',apiCall:'DataCopy(localBuf, gmData, count)',api:'DataCopy',
   desc:'每张 GPU 先把输入切分为分片0~3。颜色仅表示分片编号，不表示 GPU 身份。',
   stageMain:'PARTITION',stageSub:'输入切分为分片0~3',
   srcLink:.07,gatherLink:.03,
   gpuFill:[[.32,.32,.32,.32],[.32,.32,.32,.32],[.32,.32,.32,.32],[.32,.32,.32,.32]],
   aggTokens:[[],[],[],[]],resultTokens:[[],[],[],[]],pkts:[],pktGap:90,pktDur:820,loopPackets:false,
   hi:[8,9],rel:[0,1,2,3,4,5,6,7,8,9,10]},
  {num:1,title:'阶段 2/3：Reduce-Scatter 按编号汇聚',apiCall:'ReduceScatter(sendBuf, recvBuf, recvCount, dataType, op, strideCount)',api:'ReduceScatter',
   desc:'同编号分片开始汇聚：所有分片0进入 GPU0，所有分片1进入 GPU1，以此类推。',
   stageMain:'REDUCE-SCATTER',stageSub:'同编号分片汇聚到负责GPU',
   srcLink:.42,gatherLink:.04,
   gpuFill:[[.95,.16,.16,.16],[.16,.95,.16,.16],[.16,.16,.95,.16],[.16,.16,.16,.95]],
   aggTokens:[['A0','B0'],['A1','B1'],['A2','B2'],['A3','B3']],
   resultTokens:[[],[],[],[]],pkts:PACKETS_SOURCE_TO_GPU,pktGap:70,pktDur:900,loopPackets:true,
   hi:[16,17,18,19,20,21],rel:[11,12,13,14,15,16,17,18,19,20,21,22]},
  {num:2,title:'阶段 2/3：Reduce-Scatter 完成局部归并',apiCall:'ReduceScatter(..., repeat)',api:'ReduceScatter',
   desc:'各 GPU 在本地完成归并，得到对应的 R0~R3，每张卡只持有一份结果分片。',
   stageMain:'REDUCE-SCATTER',stageSub:'每卡产出一个归并结果 R_i',
   srcLink:.55,gatherLink:.05,
   gpuFill:[[.95,.18,.18,.18],[.18,.95,.18,.18],[.18,.18,.95,.18],[.18,.18,.18,.95]],
   aggTokens:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
   resultTokens:[['R0'],['R1'],['R2'],['R3']],pkts:PACKETS_GPU_TO_AGG,pktGap:140,pktDur:880,loopPackets:true,
   hi:[18,20,21],rel:[16,17,18,19,20,21,22]},
  {num:3,title:'阶段切换：SyncAll 同步屏障',apiCall:'SyncAll() / SyncAll(gmWorkspace, ubWorkspace, usedCores)',api:'SyncAll',
   desc:'Reduce-Scatter 与 AllGather 之间插入同步屏障，确保所有核在同一阶段边界。',
   stageMain:'PHASE SYNC',stageSub:'SyncAll 保证阶段一致',
   srcLink:.16,gatherLink:.08,
   gpuFill:[[.8,.25,.25,.25],[.25,.8,.25,.25],[.25,.25,.8,.25],[.25,.25,.25,.8]],
   aggTokens:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
   resultTokens:[['R0'],['R1'],['R2'],['R3']],pkts:[],pktGap:90,pktDur:820,loopPackets:false,
   hi:[23],rel:[23]},
  {num:4,title:'阶段 3/3：AllGather 广播补齐结果',apiCall:'AllGather(sendBuf, recvBuf, sendCount, dataType, strideCount)',api:'AllGather',
   desc:'各卡互相广播已有的 R_i，让每张 GPU 都补齐缺失分片。',
   stageMain:'ALL-GATHER',stageSub:'交换 R0~R3 并补齐完整结果',
   srcLink:.08,gatherLink:.48,
   gpuFill:[[.72,.72,.72,.72],[.72,.72,.72,.72],[.72,.72,.72,.72],[.72,.72,.72,.72]],
   aggTokens:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
   resultTokens:[['R0','R3'],['R1','R0'],['R2','R1'],['R3','R2']],pkts:PACKETS_AGG_TO_RESULT,pktGap:74,pktDur:930,loopPackets:true,
   hi:[25,26,27,28,29,30],rel:[24,25,26,27,28,29,30,31]},
  {num:5,title:'完成：DataCopy 写回全局内存',apiCall:'DataCopy(gmOut, localOut, count)',api:'DataCopy',
   desc:'AllGather 已完成，全量结果 R0~R3 在每张卡就绪，最后执行 DataCopy 回写。',
   stageMain:'ALLREDUCE DONE',stageSub:'每张GPU都持有完整 R0~R3',
   srcLink:.05,gatherLink:.2,
   gpuFill:[[.95,.95,.95,.95],[.95,.95,.95,.95],[.95,.95,.95,.95],[.95,.95,.95,.95]],
   aggTokens:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
   resultTokens:[['R0','R1','R2','R3'],['R0','R1','R2','R3'],['R0','R1','R2','R3'],['R0','R1','R2','R3']],
   pkts:[],pktGap:90,pktDur:820,loopPackets:false,
   hi:[32,33,34],rel:[32,33,34,35]},
];

const DETAIL_STATES = [
  {
    summary:'输入已切分完成，下一步会按“分片编号”汇聚到对应 GPU。',
    transferNote:'本步只做本地 DataCopy，不发生跨 GPU 搬运。',
    transfers:[],
    reduce:[[],[],[],[]],
    distTitle:'每张 GPU 负责的分片编号',
    dist:[
      {gpu:'GPU0',tokens:['分片0']},
      {gpu:'GPU1',tokens:['分片1']},
      {gpu:'GPU2',tokens:['分片2']},
      {gpu:'GPU3',tokens:['分片3']},
    ]
  },
  {
    summary:'同编号分片开始汇聚到固定 GPU，先完成第一轮局部累加。',
    transfers:[
      {from:'A0/B0/C0/D0',to:'GPU0',tokens:['分片0']},
      {from:'A1/B1/C1/D1',to:'GPU1',tokens:['分片1']},
      {from:'A2/B2/C2/D2',to:'GPU2',tokens:['分片2']},
      {from:'A3/B3/C3/D3',to:'GPU3',tokens:['分片3']},
    ],
    reduce:[['A0','B0'],['A1','B1'],['A2','B2'],['A3','B3']],
    distTitle:'首轮后各 GPU 的局部结果',
    dist:[
      {gpu:'GPU0',tokens:['A0','B0']},
      {gpu:'GPU1',tokens:['A1','B1']},
      {gpu:'GPU2',tokens:['A2','B2']},
      {gpu:'GPU3',tokens:['A3','B3']},
    ]
  },
  {
    summary:'Reduce-Scatter 收敛完成，四个归并结果分片 R0~R3 已产生。',
    transfers:[
      {from:'GPU0',to:'R0 归并槽',tokens:['R0']},
      {from:'GPU1',to:'R1 归并槽',tokens:['R1']},
      {from:'GPU2',to:'R2 归并槽',tokens:['R2']},
      {from:'GPU3',to:'R3 归并槽',tokens:['R3']},
    ],
    reduce:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
    distTitle:'Reduce-Scatter 输出（每卡 1 份）',
    dist:[
      {gpu:'GPU0',tokens:['R0']},
      {gpu:'GPU1',tokens:['R1']},
      {gpu:'GPU2',tokens:['R2']},
      {gpu:'GPU3',tokens:['R3']},
    ]
  },
  {
    summary:'SyncAll 对齐阶段边界，确保全部 GPU 完成前半程。',
    transferNote:'本步不搬运数据，只做阶段同步。',
    transfers:[],
    reduce:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
    distTitle:'同步后仍保持每卡 1 份结果',
    dist:[
      {gpu:'GPU0',tokens:['R0']},
      {gpu:'GPU1',tokens:['R1']},
      {gpu:'GPU2',tokens:['R2']},
      {gpu:'GPU3',tokens:['R3']},
    ]
  },
  {
    summary:'AllGather 广播进行中：各 GPU 正在交换 R_i，补齐缺失分片。',
    transfers:[
      {from:'R0',to:'GPU1/GPU2/GPU3',tokens:['R0']},
      {from:'R1',to:'GPU0/GPU2/GPU3',tokens:['R1']},
      {from:'R2',to:'GPU0/GPU1/GPU3',tokens:['R2']},
      {from:'R3',to:'GPU0/GPU1/GPU2',tokens:['R3']},
    ],
    reduce:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
    distTitle:'AllGather 进行中：已补齐部分结果',
    dist:[
      {gpu:'GPU0',tokens:['R0','R3']},
      {gpu:'GPU1',tokens:['R1','R0']},
      {gpu:'GPU2',tokens:['R2','R1']},
      {gpu:'GPU3',tokens:['R3','R2']},
    ]
  },
  {
    summary:'AllGather 完成，所有 GPU 已持有完整 R0~R3。',
    transferNote:'无跨卡搬运，最后执行 DataCopy 回写。',
    transfers:[],
    reduce:[['A0','B0','C0','D0'],['A1','B1','C1','D1'],['A2','B2','C2','D2'],['A3','B3','C3','D3']],
    distTitle:'完成态：每张 GPU 全量结果一致',
    dist:[
      {gpu:'GPU0',tokens:['R0','R1','R2','R3']},
      {gpu:'GPU1',tokens:['R0','R1','R2','R3']},
      {gpu:'GPU2',tokens:['R0','R1','R2','R3']},
      {gpu:'GPU3',tokens:['R0','R1','R2','R3']},
    ]
  }
];

const API_DOCS = {
  'DataCopy':{name:'DataCopy',badge:'badge-basic',badgeText:'基础 API · 数据搬运',color:'var(--blue)',
    params:[['dst / src','GM 与 LocalTensor 间的源/目标地址'],['count','参与搬运的数据个数（元素数）'],['DataCopyParams','可选，支持连续/非连续搬运配置']],
    desc:'基础数据搬运接口，负责 GM 与 Local Memory 双向传输，是集合通信前后最常见的数据通路接口。',
    tips:[{cls:'tip-a',t:'Step 0 通常执行 GM → Local 预取；Step 5 执行 Local → GM 回写。'},{cls:'tip-b',t:'文档明确支持连续与非连续搬运，复杂场景优先使用 DataCopyParams。'}]},
  'ReduceScatter':{name:'ReduceScatter',badge:'badge-hccl',badgeText:'高阶 API · HCCL Kernel',color:'var(--purple)',
    params:[['sendBuf / recvBuf','输入与输出 GM 地址'],['recvCount','每个 rank 最终接收的数据量'],['op','HCCL_REDUCE_SUM / MAX / MIN'],['strideCount','跨 rank 分片在 sendBuf 的起始偏移'],['repeat','批量下发轮次数']],
    desc:'ReduceScatter 将全体 rank 数据先归约再按 rank 均匀分散。Ring AllReduce 的前半阶段可映射到该接口语义。',
    tips:[{cls:'tip-a',t:'当 repeat > 1 时，sendBuf/recvBuf 地址按文档规则自动递推。'},{cls:'tip-b',t:'commit 控制 Prepare 时是否同步通知服务端执行。'}]},
  'AllGather':{name:'AllGather',badge:'badge-hccl',badgeText:'高阶 API · HCCL Kernel',color:'var(--purple)',
    params:[['sendCount','每个 rank 的输入元素个数'],['recvBuf','拼接后的完整输出地址'],['dataType','HCCL_DATA_TYPE_FP32/FP16/...'],['strideCount','结果块在 recvBuf 中的间隔'],['repeat','批量下发轮次数']],
    desc:'AllGather 将各 rank 分片按 rank 次序拼接并广播到所有 rank，是 Ring AllReduce 的后半阶段。',
    tips:[{cls:'tip-a',t:'recvBuf 总量通常等于 sendCount × rankSize。'},{cls:'tip-b',t:'strideCount 决定每轮结果在输出 buffer 的落点布局。'}]},
  'SyncAll':{name:'SyncAll',badge:'badge-sync',badgeText:'基础 API · 同步控制',color:'var(--green)',
    params:[['isAIVOnly','true: 仅 Vector 核同步；false: 融合场景同步'],['gmWorkspace','软同步共享状态缓存（GlobalTensor<int32_t>）'],['ubWorkspace','软同步核内状态缓存（LocalTensor<int32_t>）'],['usedCores','参与软同步的核数，默认全核']],
    desc:'跨核存在读写依赖时用于插入全核同步屏障。Ring 分阶段切换时通常在 ReduceScatter 与 AllGather 间使用。',
    tips:[{cls:'tip-c',t:'文档建议分离模式优先硬同步；软同步适合纯 Vector 场景。'},{cls:'tip-b',t:'软同步对 workspace 有最小空间和初始化约束，需严格按文档配置。'}]},
};

const CODE_LINES = [
  {t:`<span class="kw">extern "C"</span> <span class="kw">__global__ __aicore__</span>`,sec:''},
  {t:`<span class="kw">void</span> <span class="fn">ring_allreduce</span>(`,sec:''},
  {t:`    <span class="ty">__gm__ float</span>* <span class="pm">sendGm</span>,`,sec:''},
  {t:`    <span class="ty">__gm__ float</span>* <span class="pm">recvGm</span>,`,sec:''},
  {t:`    <span class="ty">GM_ADDR</span> <span class="pm">workspaceGM</span>, <span class="ty">GM_ADDR</span> <span class="pm">tilingGM</span>) {`,sec:''},
  {t:`  <span class="ty">int</span> <span class="pm">n</span> = <span class="pm">TOTAL_COUNT</span>;`,sec:''},
  {t:`  <span class="ty">TPipe</span> <span class="pm">pipe</span>;`,sec:''},
  {t:`  <span class="ty">TQue</span>&lt;<span class="ty">VECIN</span>, <span class="num">2</span>&gt; <span class="pm">inQue</span>;`,sec:''},
  {t:`  <span class="ty">LocalTensor</span>&lt;<span class="ty">float</span>&gt; <span class="pm">localIn</span> = <span class="pm">inQue</span>.<span class="fn">AllocTensor</span>&lt;<span class="ty">float</span>&gt;();`,sec:'STEP 0 · DataCopy  GM → Local'},
  {t:`  <span class="fn">DataCopy</span>(<span class="pm">localIn</span>, <span class="pm">sendGm</span>, <span class="pm">n</span>);`,sec:''},
  {t:``,sec:''},
  {t:`  <span class="ty">Hccl</span> <span class="pm">hccl</span>;`,sec:'STEP 1-2 · ReduceScatter'},
  {t:`  <span class="fn">REGISTER_TILING_DEFAULT</span>(<span class="pm">RingAllReduceTilingData</span>);`,sec:''},
  {t:`  <span class="fn">GET_TILING_DATA_WITH_STRUCT</span>(<span class="pm">RingAllReduceTilingData</span>, <span class="pm">tilingData</span>, <span class="pm">tilingGM</span>);`,sec:''},
  {t:`  <span class="pm">hccl</span>.<span class="fn">SetCcTilingV2</span>(<span class="fn">offsetof</span>(<span class="pm">RingAllReduceTilingData</span>, <span class="pm">reduceScatterCcTiling</span>));`,sec:''},
  {t:``,sec:''},
  {t:`  <span class="ty">HcclHandle</span> <span class="pm">rsHandle</span> = <span class="pm">hccl</span>.<span class="fn">ReduceScatter</span>&lt;<span class="kw">true</span>&gt;(`,sec:''},
  {t:`      <span class="pm">sendGm</span>, <span class="pm">workspaceGM</span>,`,sec:''},
  {t:`      <span class="pm">tilingData</span>.<span class="pm">recvCount</span>,`,sec:''},
  {t:`      <span class="ty">HcclDataType</span>::<span class="pm">HCCL_DATA_TYPE_FP32</span>,`,sec:''},
  {t:`      <span class="ty">HcclReduceOp</span>::<span class="pm">HCCL_REDUCE_SUM</span>,`,sec:''},
  {t:`      <span class="pm">tilingData</span>.<span class="pm">strideCount</span>);`,sec:''},
  {t:``,sec:''},
  {t:`  <span class="fn">SyncAll</span>(); <span class="cm">// ReduceScatter → AllGather 阶段切换</span>`,sec:'STEP 3 · SyncAll'},
  {t:``,sec:''},
  {t:`  <span class="pm">hccl</span>.<span class="fn">SetCcTilingV2</span>(<span class="fn">offsetof</span>(<span class="pm">RingAllReduceTilingData</span>, <span class="pm">allGatherCcTiling</span>));`,sec:'STEP 4 · AllGather'},
  {t:`  <span class="ty">HcclHandle</span> <span class="pm">agHandle</span> = <span class="pm">hccl</span>.<span class="fn">AllGather</span>&lt;<span class="kw">true</span>&gt;(`,sec:''},
  {t:`      <span class="pm">workspaceGM</span>, <span class="pm">recvGm</span>,`,sec:''},
  {t:`      <span class="pm">tilingData</span>.<span class="pm">recvCount</span>,`,sec:''},
  {t:`      <span class="ty">HcclDataType</span>::<span class="pm">HCCL_DATA_TYPE_FP32</span>,`,sec:''},
  {t:`      <span class="pm">tilingData</span>.<span class="pm">strideCount</span>);`,sec:''},
  {t:``,sec:''},
  {t:`  <span class="ty">LocalTensor</span>&lt;<span class="ty">float</span>&gt; <span class="pm">localOut</span> = <span class="pm">inQue</span>.<span class="fn">AllocTensor</span>&lt;<span class="ty">float</span>&gt;();`,sec:'STEP 5 · DataCopy  Local → GM'},
  {t:`  <span class="fn">DataCopy</span>(<span class="pm">localOut</span>, <span class="pm">recvGm</span>, <span class="pm">n</span>);`,sec:''},
  {t:`  <span class="fn">DataCopy</span>(<span class="pm">recvGm</span>, <span class="pm">localOut</span>, <span class="pm">n</span>);`,sec:''},
  {t:`}`,sec:''},
];

let cur=0,playing=false,playTimer=null,pkgTimers=[];

function renderTrack(){
  const t=document.getElementById('stepTrack');t.innerHTML='';
  STEPS.forEach((s,i)=>{const d=document.createElement('div');d.className='step-pip'+(i===cur?' active':i<cur?' done':'');d.onclick=()=>goto(i);t.appendChild(d);});
  document.getElementById('stepNum').textContent=cur;
}

function setChunkFocus(idx){
  if(idx===-1){
    document.body.classList.remove('chunk-focus');
    document.body.removeAttribute('data-focus');
    return;
  }
  document.body.classList.add('chunk-focus');
  document.body.setAttribute('data-focus',String(idx));
}

function bindLegendFocus(){
  for(let i=0;i<4;i++){
    const el=document.getElementById(`legend-${i}`);
    if(!el)continue;
    el.setAttribute('data-chunk',String(i));
    el.addEventListener('mouseenter',()=>setChunkFocus(i));
    el.addEventListener('mouseleave',()=>setChunkFocus(-1));
  }
}

function renderLegend(s){
  const active=new Set();
  (s.pkts||[]).forEach(p=>active.add(p.c));
  (s.aggTokens||[]).forEach(row=>(row||[]).forEach(t=>active.add(tokenChunkIdx(t))));
  (s.resultTokens||[]).forEach(row=>(row||[]).forEach(t=>active.add(tokenChunkIdx(t))));
  if(s.num===0||s.num===5||active.size===0){[0,1,2,3].forEach(i=>active.add(i));}
  for(let i=0;i<4;i++){
    const el=document.getElementById(`legend-${i}`);
    if(el)el.classList.toggle('on',active.has(i));
  }
}

function renderApi(s){
  const doc=API_DOCS[s.api];if(!doc)return;
  const params=doc.params.map(([n,d])=>`<div class="param-item"><div class="pn">${n}</div><div class="pd">${d}</div></div>`).join('');
  const tips=doc.tips.map(t=>`<div class="tip ${t.cls}">${t.t}</div>`).join('');
  document.getElementById('apiPanel').innerHTML=`
    <div class="api-name-row" style="color:${doc.color}">${doc.name}</div>
    <div style="padding:0 16px 12px"><span class="api-badge ${doc.badge}">${doc.badgeText}</span></div>
    <div class="doc-lbl">功能描述</div>
    <div class="desc-body">${doc.desc}</div>
    ${tips}
    <div class="doc-lbl" style="margin-top:4px">参数说明</div>
    <div style="border-top:1px solid var(--border)">${params}</div>
    <div style="height:14px"></div>`;
}

function renderCode(s){
  const hiSet=new Set(s.hi),relSet=new Set(s.rel);
  let html='',ln=1,lastSec=null;
  CODE_LINES.forEach((cl,i)=>{
    if(cl.sec&&cl.sec!==lastSec){html+=`<div class="code-sec-label">${cl.sec}</div>`;lastSec=cl.sec;}
    const cls=hiSet.has(i)?'hi2':relSet.has(i)?'hi':'';
    html+=`<div class="cl ${cls}" id="cl${i}"><span class="ln">${ln}</span><span class="ct">${cl.t||' '}</span></div>`;ln++;
  });
  document.getElementById('codePanel').innerHTML=html;
  const f=document.getElementById(`cl${s.hi[0]}`);
  if(f)setTimeout(()=>f.scrollIntoView({behavior:'smooth',block:'center'}),80);
}

function tokenChunkIdx(token){
  if(typeof token!=='string'||!token.length)return 0;
  const first=token[0];
  if(first>='A'&&first<='D')return first.charCodeAt(0)-65;
  if(first==='R'){
    const n=parseInt(token.slice(1),10);
    if(!Number.isNaN(n)&&n>=0&&n<=3)return n;
  }
  const matched=token.match(/([0-3])(?!.*[0-3])/);
  if(matched)return Number(matched[1]);
  return 0;
}

function tokenClass(token){
  const idx=tokenChunkIdx(token);
  return ['token-a','token-b','token-c','token-d'][idx];
}

function tokenChip(token){
  return `<span class="mini-token ${tokenClass(token)}" data-chunk="${tokenChunkIdx(token)}">${token}</span>`;
}

function renderFormula(parts){
  if(!parts||!parts.length)return '<span class="tx-empty">等待归并</span>';
  return parts.map((p,i)=>`${i?'<span class="plus">+</span>':''}${tokenChip(p)}`).join('');
}

function renderDetail(s){
  const st = DETAIL_STATES[s.num];
  if(!st)return;
  document.getElementById('chunkNow').innerHTML = `说明：色块只表示分片编号。<b>A0</b>=来源A的分片0，<b>R0</b>=分片0归并结果。<br>${st.summary}`;

  const transferHtml=st.transfers.map(t=>`
    <div class="tx-item">
      <span class="tx-route">${t.from} -> ${t.to}</span>
      ${(t.tokens&&t.tokens.length?t.tokens:[t.token]).map(tokenChip).join('')}
    </div>
  `).join('');
  const transferList=document.getElementById('transferList');
  transferList.innerHTML=transferHtml||`<div class="tx-empty">${st.transferNote||'本轮无搬运。'}</div>`;
  if(transferHtml&&st.transferNote){
    transferList.innerHTML+=`<div class="tx-empty">${st.transferNote}</div>`;
  }

  document.getElementById('reduceList').innerHTML = st.reduce.map((parts,idx)=>`
    <div class="reduce-item">
      <div class="reduce-id">R${idx}</div>
      <div class="reduce-expr">${renderFormula(parts)}</div>
    </div>
  `).join('');

  document.getElementById('distTitle').textContent=st.distTitle||'当前结果分布';
  document.getElementById('distList').innerHTML = st.dist.map(row=>`
    <div class="dist-item">
      <div class="dist-gpu">${row.gpu}</div>
      <div class="dist-tokens">${(row.tokens||[]).map(tokenChip).join('')||'<span class="tx-empty">—</span>'}</div>
    </div>
  `).join('');
}

function renderSources(){
  const layer=document.getElementById('sourceLayer');
  let html='';
  for(let g=0;g<4;g++){
    const x=POS.x[g],y=POS.srcY;
    html+=`<g transform="translate(${x},${y})" class="card-group">
      <title>源数据 ${SOURCE_NAMES[g]}：包含分片0~3，将被分发到不同GPU进行归并</title>
      <text class="src-tag" x="0" y="-56">源 ${SOURCE_NAMES[g]}</text>
      <rect class="src-card" x="-58" y="-46" width="116" height="92" rx="10"/>`;
    for(let c=0;c<4;c++){
      const off=GRID_OFF[c];
      html+=`<rect data-chunk="${c}" x="${off.x-21}" y="${off.y-14}" width="42" height="28" rx="6" fill="${COLORS[c]}" fill-opacity=".36" stroke="rgba(17,17,17,.08)" stroke-width=".8"/>`;
      html+=`<text data-chunk="${c}" class="cell-tag" x="${off.x}" y="${off.y+.5}">${SOURCE_NAMES[g]}${c}</text>`;
    }
    html+='</g>';
  }
  layer.innerHTML=html;
}

function renderGpus(s){
  const layer=document.getElementById('gpuLayer');
  let html='';
  for(let g=0;g<4;g++){
    const x=POS.x[g],y=POS.gpuY;
    html+=`<g transform="translate(${x},${y})" class="card-group">
      <title>GPU${g}：负责归并分片${g}的数据，接收来自所有源的同编号分片</title>
      <text class="gpu-node-label" x="0" y="-52">GPU${g}</text>
      <text class="gpu-role" x="0" y="-38">负责 ${SHARD_NAMES[g]}</text>
      <rect class="gpu-node" x="-56" y="-28" width="112" height="68" rx="13"/>`;
    for(let c=0;c<4;c++){
      const fill=Math.max(0,Math.min(1,s.gpuFill[g][c]||0));
      html+=`<rect data-chunk="${c}" x="${-34+c*18}" y="8" width="16" height="14" rx="5" fill="${COLORS[c]}" fill-opacity="${(0.12+fill*0.78).toFixed(2)}" stroke="rgba(17,17,17,.08)" stroke-width=".7"/>`;
    }
    html+='</g>';
  }
  layer.innerHTML=html;
}

function renderAgg(s){
  const layer=document.getElementById('aggLayer');
  let html='';
  for(let i=0;i<4;i++){
    const x=POS.x[i],y=POS.aggY;
    const parts=s.aggTokens[i]||[];
    const expr=parts.length?parts.join('+'):'等待汇聚';
    html+=`<g transform="translate(${x},${y})" class="card-group">
      <title>归并结果 R${i}：分片${i}的归并输出，由GPU${i}计算得到</title>
      <rect class="agg-card" x="-68" y="-28" width="136" height="56" rx="12"/>
      <text class="agg-title" x="0" y="-8">R${i}</text>
      <text class="agg-expr" x="0" y="12">${expr}</text>
    </g>`;
  }
  layer.innerHTML=html;
}

function renderResults(s){
  const layer=document.getElementById('resultLayer');
  let html='';
  for(let g=0;g<4;g++){
    const x=POS.x[g],y=POS.resY;
    const tokenSet=new Set(s.resultTokens[g]||[]);
    html+=`<g transform="translate(${x},${y})" class="card-group">
      <title>GPU${g} 最终结果：AllGather后该GPU持有的完整归并结果</title>
      <text class="result-tag" x="0" y="-56">GPU${g} 结果</text>
      <rect class="result-card" x="-58" y="-46" width="116" height="92" rx="10"/>`;
    for(let c=0;c<4;c++){
      const has=tokenSet.has(`R${c}`);
      const off=GRID_OFF[c];
      const op=(has?0.82:0.12).toFixed(2);
      html+=`<rect data-chunk="${c}" x="${off.x-21}" y="${off.y-14}" width="42" height="28" rx="6" fill="${COLORS[c]}" fill-opacity="${op}" stroke="rgba(17,17,17,.08)" stroke-width=".8"/>`;
      html+=`<text data-chunk="${c}" class="cell-tag" x="${off.x}" y="${off.y+.5}" fill-opacity="${has?1:.35}">R${c}</text>`;
    }
    html+='</g>';
  }
  layer.innerHTML=html;
}

function renderLinks(s){
  const srcOpacity=Math.max(0,Math.min(1,s.srcLink||0));
  const gatherOpacity=Math.max(0,Math.min(1,s.gatherLink||0));
  document.getElementById('srcLinkLayer').innerHTML=SOURCE_LINKS.map(l=>`
    <line x1="${l.from.x}" y1="${l.from.y}" x2="${l.to.x}" y2="${l.to.y}" stroke="${COLORS[l.c]}" stroke-width="1.2" stroke-opacity="${(0.06+srcOpacity*0.36).toFixed(2)}"/>
  `).join('');
  document.getElementById('gatherLinkLayer').innerHTML=GATHER_LINKS.map(l=>`
    <line x1="${l.from.x}" y1="${l.from.y}" x2="${l.to.x}" y2="${l.to.y}" stroke="${COLORS[l.c]}" stroke-width="1.2" stroke-opacity="${(0.05+gatherOpacity*0.34).toFixed(2)}"/>
  `).join('');
}

function renderCenter(s){
  const m=document.getElementById('ctMain');
  const sub=document.getElementById('ctSub');
  m.textContent=s.stageMain;
  sub.textContent=s.stageSub;
  if(s.num===3||s.num===5){
    m.style.color='var(--green)';
    sub.style.color='var(--green)';
  }else{
    m.style.color='var(--text2)';
    sub.style.color='var(--text3)';
  }
}

function clearPkts(){pkgTimers.forEach(clearTimeout);pkgTimers=[];document.getElementById('packetLayer').innerHTML='';}

function resolveAnchor(ref){
  if(ref.kind==='src')return srcCellPos(ref.idx,ref.shard);
  if(ref.kind==='gpu')return gpuPos(ref.idx);
  if(ref.kind==='agg')return aggPos(ref.idx);
  if(ref.kind==='res')return resultCellPos(ref.idx,ref.shard);
  return {x:0,y:0};
}

function launchPkts(s){
  if(!s.pkts||!s.pkts.length)return;
  const layer=document.getElementById('packetLayer');
  const gap=s.pktGap||90;
  const dur=s.pktDur||860;
  s.pkts.forEach((p,i)=>{
    const t=setTimeout(()=>{
      const from=resolveAnchor(p.from),to=resolveAnchor(p.to),col=COLORS[p.c];
      const dx=to.x-from.x,dy=to.y-from.y;
      const len=Math.hypot(dx,dy)||1;
      const nx=-dy/len,ny=dx/len;
      const baseLane=(p.c-1.5)*3.6;
      const refLane=((p.from.idx??0)-1.5)*0.9;
      const lane=baseLane+refLane;
      const sx=from.x+nx*lane,sy=from.y+ny*lane;
      const ex=to.x+nx*lane,ey=to.y+ny*lane;
      const g=document.createElementNS('http://www.w3.org/2000/svg','g');
      g.setAttribute('data-chunk',String(p.c));
      g.setAttribute('transform',`translate(${sx.toFixed(2)},${sy.toFixed(2)})`);
      const box=document.createElementNS('http://www.w3.org/2000/svg','rect');
      box.setAttribute('class','pkt-chip');
      box.setAttribute('x','-20');
      box.setAttribute('y','-12');
      box.setAttribute('width','40');
      box.setAttribute('height','24');
      box.setAttribute('rx','8');
      box.setAttribute('fill',col);
      box.setAttribute('filter','url(#pktShadow)');
      const lbl=document.createElementNS('http://www.w3.org/2000/svg','text');
      lbl.setAttribute('class','packet-lbl');
      lbl.setAttribute('x','0');
      lbl.setAttribute('y','1');
      lbl.setAttribute('fill','#1f2023');
      lbl.textContent=p.l;
      g.appendChild(box);g.appendChild(lbl);layer.appendChild(g);
      const start=performance.now();
      function anim(now){
        const pct=Math.min(1,(now-start)/dur);
        const e=pct<.5?2*pct*pct:1-Math.pow(-2*pct+2,2)/2;
        const x=sx+(ex-sx)*e,y=sy+(ey-sy)*e;
        const op=pct>.88?(1-(pct-.88)/.12):1;
        g.setAttribute('transform',`translate(${x.toFixed(2)},${y.toFixed(2)})`);
        g.setAttribute('opacity',op.toFixed(2));
        if(pct<1)requestAnimationFrame(anim);else g.remove();
      }
      requestAnimationFrame(anim);
    },i*gap);
    pkgTimers.push(t);
  });
  if(s.loopPackets){
    const loop=setTimeout(()=>{if(cur===s.num)launchPkts(s);},s.pkts.length*gap+dur+280);
    pkgTimers.push(loop);
  }
}

function goto(n){
  clearPkts();cur=Math.max(0,Math.min(STEPS.length-1,n));
  const s=STEPS[cur];
  renderTrack();
  renderLegend(s);
  document.getElementById('stepTitle').textContent=s.title;
  document.getElementById('stepApi').textContent=s.apiCall;
  document.getElementById('stepFoot').textContent=s.desc;
  renderApi(s);
  renderCode(s);
  renderDetail(s);
  renderLinks(s);
  renderSources();
  renderGpus(s);
  renderAgg(s);
  renderResults(s);
  renderCenter(s);
  document.getElementById('btnPrev').disabled=cur===0;
  document.getElementById('btnNext').disabled=cur===STEPS.length-1;
  setTimeout(()=>launchPkts(s),180);
}

const btnPlay=document.getElementById('btnPlay');
btnPlay.onclick=()=>{
  playing=!playing;
  btnPlay.textContent=playing?'⏸  暂停':'▶  自动播放';
  btnPlay.classList.toggle('playing',playing);
  if(playing){if(cur===STEPS.length-1)goto(0);sched();}else clearTimeout(playTimer);
};
function sched(){
  if(!playing)return;
  const ms=3200;
  playTimer=setTimeout(()=>{if(cur<STEPS.length-1){goto(cur+1);sched();}else{playing=false;btnPlay.textContent='▶  自动播放';btnPlay.classList.remove('playing');}},ms);
}
function stopPlay(){playing=false;clearTimeout(playTimer);btnPlay.textContent='▶  自动播放';btnPlay.classList.remove('playing');}
document.getElementById('btnPrev').onclick=()=>{stopPlay();goto(cur-1);};
document.getElementById('btnNext').onclick=()=>{stopPlay();goto(cur+1);};
document.addEventListener('keydown',e=>{
  if(e.key==='ArrowRight'||e.key==='ArrowDown'){if(cur<STEPS.length-1)goto(cur+1);}
  else if(e.key==='ArrowLeft'||e.key==='ArrowUp'){if(cur>0)goto(cur-1);}
  else if(e.key===' '){e.preventDefault();btnPlay.click();}
});
bindLegendFocus();
goto(0);
