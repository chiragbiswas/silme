/* Distances in three weighted blocks. Categorical values represent one-hot
   coordinates. The root block is a unit-normalized multi-hot vector. */
function buildFeatures(rows) {
 const n=rows.length;
 const columns=rows[0].sound.map((_,j)=>rows.map(r=>r.sound[j]));
 const stats=columns.map(col=>{
  const avg=col.reduce((a,b)=>a+b,0)/n;
  const sd=Math.sqrt(col.reduce((a,b)=>a+(b-avg)**2,0)/n);
  return {avg,sd:sd||1};
 });
 const sound=rows.map(r=>r.sound.map((x,j)=>(x-stats[j].avg)/stats[j].sd));
 const distances=[0,1,2].map(()=>new Float64Array(n*n));
 for(let i=0;i<n;i++)for(let j=0;j<i;j++){
  const a=rows[i],b=rows[j],index=i*n+j,reverse=j*n+i;
  const overlap=a.roots.filter(root=>b.roots.includes(root)).length;
  const diff=sound[i].reduce((total,x,k)=>total+(x-sound[j][k])**2,0);
  distances[0][index]=distances[0][reverse]=diff;
  distances[1][index]=distances[1][reverse]=.5*(a.domain!==b.domain)+.35*(a.code!==b.code)+.15*(a.pos!==b.pos);
  distances[2][index]=distances[2][reverse]=2-2*overlap/Math.sqrt(a.roots.length*b.roots.length);
 }
 // Give each block the same mean squared distance before applying user weights.
 const scales=distances.map(d=>d.reduce((a,b)=>a+b,0)/(n*(n-1)));
 distances.forEach((d,k)=>{for(let i=0;i<d.length;i++)d[i]/=scales[k]});
 return {distances,scales,stats};
}
function combined(blocks,weights) {
 const result=new Float64Array(blocks[0].length);
 const total=weights.reduce((a,b)=>a+b);
 for(let i=0;i<result.length;i++)result[i]=blocks.reduce((sum,d,j)=>sum+d[i]*weights[j],0)/total;
 return result;
}
function nearest(matrix,n,k=15){
 const indices=[],distances=[];
 for(let i=0;i<n;i++){
  const idx=[i],d=[0];
  for(let j=0;j<n;j++){
   if(j===i)continue;
   const value=matrix[i*n+j];
   if(d.length===k&&value>=d[k-1])continue;
   let t=d.length;
   while(t>1&&d[t-1]>value)t--;
   idx.splice(t,0,j);d.splice(t,0,value);
   if(d.length>k){idx.pop();d.pop()}
  }
  indices.push(idx);distances.push(d.map(Math.sqrt));
 }
 return {indices,distances};
}
// Ward linkage using a nearest-neighbor chain and squared Euclidean distances.
function ward(matrix,n){
 const dist=matrix.slice(),size=new Int32Array(n).fill(1);
 const nodes=Array.from({length:n},(_,i)=>[i]),merges=[],chain=[];
 const active=new Set(nodes.map((_,i)=>i));
 while(active.size>1){
  if(!chain.length)chain.push(active.values().next().value);
  const a=chain.at(-1);
  let b=chain.at(-2),best=b===undefined?Infinity:dist[a*n+b];
  for(const j of active){
   if(j!==a&&dist[a*n+j]<best){best=dist[a*n+j];b=j}
  }
  if(b!==chain.at(-2)){chain.push(b);continue}
  chain.pop();chain.pop();
  const left=size[a],right=size[b];
  merges.push({height:best,ids:nodes[a].concat(nodes[b])});
  nodes[a]=merges.at(-1).ids;
  active.delete(b);
  for(const j of active){
   if(j===a)continue;
   const z=size[j];
   dist[a*n+j]=dist[j*n+a]=Math.max(0,((left+z)*dist[a*n+j]+(right+z)*dist[b*n+j]-z*best)/(left+right+z));
  }
  size[a]+=size[b];
 }
 merges.sort((a,b)=>a.height-b.height);
 return merges;
}
function cut(merges,n,count){
 const labels=Array.from({length:n},(_,i)=>i);
 for(const m of merges.slice(0,n-count)){
  const id=m.ids[0];
  for(const j of m.ids)labels[j]=id;
 }
 const groups=new Map();
 labels.forEach((id,i)=>{
  if(!groups.has(id))groups.set(id,[]);
  groups.get(id).push(i);
 });
 const sorted=[...groups.values()].sort((a,b)=>b.length-a.length);
 sorted.forEach((members,c)=>members.forEach(i=>labels[i]=c));
 return labels;
}
function compute(features,weights,count){
 const matrix=combined(features.distances,weights),n=Math.sqrt(matrix.length);
 const {indices,distances}=nearest(matrix,n);
 const labels=cut(ward(matrix,n),n,count);
 let seed=42;
 const random=()=>((seed=Math.imul(seed,1664525)+1013904223>>>0)/4294967296);
 const model=new UMAP.UMAP({nComponents:3,nNeighbors:15,minDist:.14,nEpochs:180,random});
 model.setPrecomputedKNN(indices,distances);
 const xyz=model.fit(indices.map((_,i)=>[i]));
 const neighbors=indices.map(a=>a.slice(1,6));
 const total=weights.reduce((a,b)=>a+b);
 const contributions=neighbors.map((list,i)=>list.map(j=>features.distances.map((d,k)=>d[i*n+j]*weights[k]/total)));
 return {xyz:xyz.map(v=>v.map(x=>+x.toFixed(4))),labels,neighbors,contributions};
}
if(typeof module!=='undefined'&&module.exports)module.exports={buildFeatures,compute,cut,ward,combined,nearest};
