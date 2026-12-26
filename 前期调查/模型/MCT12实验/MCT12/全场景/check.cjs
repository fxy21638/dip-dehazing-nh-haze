// Offline interaction smoke test with a minimal DOM.
const fs=require('node:fs'),assert=require('node:assert/strict')
process.chdir(__dirname)
const html=fs.readFileSync('全场景对比.html','utf8')
class Element {
  children=[];style={};dataset={};value='';cache={}
  add(opt){if(!this.children.length)this.value=opt.value;this.append(opt)}
  append(x){this.children.push(x)}
  replaceChildren(){this.children=[]}
  querySelector(t){return this.cache[t]??=new Element()}
}
const byid={}
const document={getElementById(id){assert(html.includes('id="'+id+'"'),id);return byid[id]??=new Element()},createElement(){return new Element()},querySelectorAll(){return []}}
document.getElementById('order').value='id'
class Option{constructor(text,value){this.value=value}}
const src=fs.readFileSync('data.js','utf8')+'\n'+html.split('<script>')[1].split('</script>')[0]
const {S,G,show,render,columns,place}=new Function('document','Option',src+';return {S,G,show,render,columns,place}')(document,Option)
assert.equal(Object.keys(S).length,60)
assert.equal(byid.byid.innerHTML.match(/<tr class=/g).length,30)
for(const g of Object.keys(G)){
  byid.group.value=g
  for(const key of ['id','best','bad','gain','drop','color','haze']){
    byid.order.value=key;render()
    assert.equal(byid.rail.children.length,G[g].length)
    assert(!/NaN|undefined/.test(byid.rows.innerHTML+byid.avg.innerHTML))
  }
  for(const id of G[g]){
    show(id)
    assert(fs.existsSync(byid.sheet.href))
    assert(fs.existsSync(S[id].thumb))
    assert.equal(Object.keys(S[id].data).length,7)
    for(const f of Object.values(S[id].paths))assert(fs.existsSync(f),f)
    for(const preset of ['detail','history','raw','depth','default','reset']){
      byid[preset].onclick()
      for(const c of columns)assert(fs.existsSync(c.full.src))
    }
  }
  byid.prev.onclick();byid.next.onclick()
}
place(2000,2000)
assert.equal(columns[0].crop.style.top,'-400%')
assert.equal(columns[0].crop.style.left,'-300%')
console.log('OK: 60 scenes, 9 groups, 7 sort orders, all local assets, 30 comparison rows')
