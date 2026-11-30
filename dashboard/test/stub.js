// DOM stub for the dashboard consistency test (dashboard/test/run.js): just enough of document/window for the page script to render into strings.

const fs=require("fs");
const mk=()=>({innerHTML:"",textContent:"",style:{},classList:{add(){},remove(){},contains(){return true},toggle(){}},dataset:{},addEventListener(){},querySelectorAll(){return []},querySelector(){return null},getBoundingClientRect(){return {height:40,width:100,top:0,left:0}},offsetHeight:40,scrollHeight:40,appendChild(){},insertAdjacentHTML(pos,h){this.innerHTML=pos==="afterbegin"?h+this.innerHTML:this.innerHTML+h;}});
const els={}; global.document={getElementById:id=>(els[id]=els[id]||mk()),querySelectorAll:()=>[],querySelector:()=>null,addEventListener(){},createElement:()=>mk(),body:mk(),documentElement:mk()};
global.window={scrollY:0,scrollTo(){},addEventListener(){},innerWidth:1400,devicePixelRatio:1}; global.location={hash:"",reloads:0,reload(){this.reloads++;}}; { const m={}; global.sessionStorage={getItem:k=>k in m?m[k]:null,setItem:(k,v)=>{m[k]=String(v);},clear:()=>{for(const k in m) delete m[k];}}; }
global.fetch=async()=>({json:async()=>({}),headers:{get(){return null}}});   // the page never fetches in the test: the checks load status.json themselves
global.setInterval=()=>0; global.setTimeout=(f)=>0; global.requestAnimationFrame=()=>0; global.getComputedStyle=()=>({getPropertyValue:()=>""});

