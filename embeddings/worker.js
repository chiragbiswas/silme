let features;
self.onmessage=({data})=>{
 try{
  if(data.rows)features=buildFeatures(data.rows);
  if(data.weights)self.postMessage({result:compute(features,data.weights,data.count),id:data.id});
 }catch(error){self.postMessage({error:error.message,id:data.id})}
};
