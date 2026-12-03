const $=id=>document.getElementById(id),file=$('file'),drop=$('drop'),prev=$('preview');let sel=null;
const err=m=>{$('err').textContent=m;$('err').classList.toggle('d-none',!m)};
function pick(f){err('');if(!f)return;
 if(!/\.(jpe?g|png)$/i.test(f.name))return err('Only JPG, JPEG and PNG files are allowed.');
 if(f.size>5*1024*1024)return err('File too large (max 5 MB).');
 sel=f;$('img').src=URL.createObjectURL(f);drop.classList.add('d-none');prev.classList.remove('d-none')}
drop.onclick=()=>file.click();file.onchange=()=>pick(file.files[0]);
['dragover','dragenter'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.add('over')}));
['dragleave','drop'].forEach(e=>drop.addEventListener(e,x=>{x.preventDefault();drop.classList.remove('over')}));
drop.addEventListener('drop',x=>pick(x.dataTransfer.files[0]));
$('remove').onclick=()=>{sel=null;file.value='';prev.classList.add('d-none');drop.classList.remove('d-none');err('')};
$('analyze').onclick=async()=>{if(!sel)return;const b=$('analyze');b.disabled=true;$('spin').classList.remove('d-none');err('');
 const fd=new FormData();fd.append('image',sel);
 try{const r=await fetch('/predict',{method:'POST',body:fd,headers:{'X-Requested-With':'fetch','X-CSRFToken':document.querySelector('meta[name=csrf-token]').content}});
  const j=await r.json();if(!r.ok)throw new Error(j.error||'Analysis failed');location.href=j.redirect}
 catch(e){err(e.message);b.disabled=false;$('spin').classList.add('d-none')}};
