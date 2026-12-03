const tb=document.getElementById('themeBtn');
if(tb)tb.onclick=()=>{const t=document.documentElement.getAttribute('data-bs-theme')==='dark'?'light':'dark';
document.documentElement.setAttribute('data-bs-theme',t);localStorage.setItem('theme',t)};
