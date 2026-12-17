const fs=require('fs')
const yaml=require('yaml')
const file='versions.yaml'
function parts(version){
  if(typeof version!=='string'||!/^(0|[1-9]\d*)(\.(0|[1-9]\d*)){2}$/.test(version)||
    !version.split('.').every(n=>Number.isSafeInteger(Number(n))))throw Error('版本号须为三段非负整数')
  return version.split('.').map(Number)
}
function higher(next,current){
  const a=parts(next),b=parts(current)
  return (a[0]-b[0]||a[1]-b[1]||a[2]-b[2])>0
}
function read(text=fs.readFileSync(file,'utf8')){
  const list=yaml.parse(text)
  if(!Array.isArray(list)||!list.length)throw Error('版本记录不能为空')
  list.forEach(({version,date,notes},i)=>{
    parts(version)
    if(i&&!higher(version,list[i-1].version))throw Error('版本号不能重复或回退')
    if(typeof notes!=='string'||!notes.trim()||!/^\d{4}-\d\d-\d\d$/.test(date))throw Error('请检查版本日期和更新日志')
  })
  return list
}
function write(list){
  const text=yaml.stringify(list)
  read(text)
  const tmp=file+'.'+require('crypto').randomUUID()+'.tmp'
  try{fs.writeFileSync(tmp,text);fs.renameSync(tmp,file)}
  finally{if(fs.existsSync(tmp))fs.unlinkSync(tmp)}
}
function edit({version,previous,notes}){
  const list=read(),item=list.find(v=>v.version===version)
  if(!item||item.notes!==previous)throw Error('版本记录已变化，请刷新页面')
  item.notes=notes
  write(list)
  return list
}
function append(list,{version,notes}){
  const current=list.at(-1).version
  if(!higher(version,current))throw Error('新版本必须高于 v'+current)
  if(typeof notes!=='string'||!notes.trim())throw Error('请填写更新日志')
  const date=new Date(Date.now()+28800000).toISOString().slice(0,10)
  return [...list,{version,date,notes:notes.trim()}]
}
module.exports={read,write,edit,append,higher}
