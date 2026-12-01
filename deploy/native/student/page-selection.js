import { button, el, notice } from './ui.js';

export function bookSelection(image, page, attach) {
  const wrap=el('div'), frame=el('div',null,'crop-frame'), box=el('div',null,'crop-box');
  const actions=el('div',null,'actions');
  let enabled=false, start, end, pointer;
  function point(event) {
    const rect=image.getBoundingClientRect();
    return {x: Math.max(0,Math.min(1,(event.clientX-rect.left)/rect.width)),
            y: Math.max(0,Math.min(1,(event.clientY-rect.top)/rect.height))};
  }
  function bounds() {
    return [Math.min(start.x,end.x),Math.min(start.y,end.y),Math.max(start.x,end.x),Math.max(start.y,end.y)];
  }
  function paint() {
    if(!start || !end){box.hidden=true;return;}
    const [l,t,r,b]=bounds();box.hidden=false;
    Object.assign(box.style,{left:l*100+'%',top:t*100+'%',width:(r-l)*100+'%',height:(b-t)*100+'%'});
  }
  const toggle=button('框选题图',()=>{
    enabled=!enabled;frame.classList.toggle('selecting',enabled);
    toggle.setAttribute('aria-pressed',String(enabled));
    toggle.textContent=enabled?'取消框选':'框选题图'; add.hidden=!enabled;
    if(!enabled){start=end=undefined;paint();add.disabled=true;}
  });
  toggle.setAttribute('aria-pressed','false');
  const add=button('把选区加入提问',async()=>{
    if(!start || !end)return;
    const [l,t,r,b]=bounds(), w=image.naturalWidth,h=image.naturalHeight;
    const width=Math.round((r-l)*w),height=Math.round((b-t)*h);
    if(width<8 || height<8){notice('请框选稍大一点的区域。');return;}
    const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
    canvas.getContext('2d').drawImage(image,l*w,t*h,(r-l)*w,(b-t)*h,0,0,width,height);
    const blob=await new Promise(resolve=>canvas.toBlob(resolve,'image/png'));
    if(!blob)throw Error('截取图片失败，请重新框选。');
    const ref={kind:'book',page,bbox:[l,t,r,b].map(v=>Math.round(v*1000))};
    attach(ref,'教材第 '+page+' 页选区',new File([blob],'教材第'+page+'页选区.png',{type:'image/png'}));
  });
  box.hidden=true;add.hidden=true;add.disabled=true;image.draggable=false;
  frame.onpointerdown=event=>{
    if(!enabled || !image.complete || !image.naturalWidth || event.button!==0)return;
    event.preventDefault();pointer=event.pointerId;frame.setPointerCapture(pointer);
    start=end=point(event);add.disabled=true;paint();
  };
  frame.onpointermove=event=>{if(event.pointerId===pointer){end=point(event);paint();}};
  frame.onpointerup=event=>{
    if(event.pointerId!==pointer)return;
    end=point(event);paint();frame.releasePointerCapture(pointer);pointer=undefined;
    add.disabled=Math.abs(start.x-end.x)*image.naturalWidth<8 || Math.abs(start.y-end.y)*image.naturalHeight<8;
  };
  frame.onpointercancel=()=>{pointer=undefined;start=end=undefined;add.disabled=true;paint();};
  frame.append(image,box);actions.append(toggle,add);wrap.append(actions,frame);return wrap;
}
