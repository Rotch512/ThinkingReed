const fs=require('fs')
const {execFile}=require('child_process')
const run=require('util').promisify(execFile)
const remote='https://github.com/Rotch512/ThinkingReed.git'
let busy=false
async function git(...args){
  try{
    return (await run('git',args,{windowsHide:true,timeout:180000,maxBuffer:8*1024*1024,
      env:{...process.env,GIT_TERMINAL_PROMPT:'0'}})).stdout.trim()
  }catch(e){
    if(e.code==='ENOENT')throw Error('未安装 Git')
    const msg=e.stderr||''
    if(/non-fast-forward|fetch first/i.test(msg))throw Error('远端有新提交，请先同步再发布')
    if(/authentication|permission|not found|denied|credentials/i.test(msg))throw Error('请检查 GitHub 登录状态和仓库权限')
    throw Error('Git '+args[0]+' 失败，请检查网络和仓库状态。'+msg.replace(/https?:\/\/\S+/g,'').slice(-220))
  }
}
const categories=['新增博客','更新博客','删除博客','网站升级','修复问题','配置调整','其他']
function subject(category,reason=''){
  if(!categories.includes(category))throw Error('请选择更新类别')
  if(typeof reason!=='string'||/[\x00-\x1f\x7f]/.test(reason))throw Error('更新理由请使用单行文字')
  const stamp=new Date(Date.now()+8*3600000).toISOString().slice(0,19).replace(/[-:]/g,'').replace('T','_')
  return stamp+' ['+category+']'+(reason.trim()?' '+reason.trim():'')
}
async function summary(){
  const diff=(await git('diff','HEAD','--name-status','--no-renames','-z')).split('\0')
  const changes=new Map()
  for(let i=0;i+1<diff.length;i+=2)changes.set(diff[i+1],diff[i])
  for(const file of (await git('ls-files','--others','--exclude-standard','-z')).split('\0'))
    if(file)changes.set(file,'A')
  const papers=new Map(),site=[0,0,0]
  const index=kind=>kind==='A'?0:kind==='D'?2:1
  for(const [file,kind] of changes){
    const match=file.match(/^papers\/([^/]+)\/(.+)$/)
    if(!match){site[index(kind)]++;continue}
    const [,id,rel]=match
    if(rel==='main.md'||!papers.has(id))papers.set(id,rel==='main.md'?index(kind):1)
  }
  const counts=[0,0,0]
  for(const n of papers.values())counts[n]++
  const suggested=papers.size?(counts[1]||counts[0]&&counts[2]?1:counts[0]?0:2):
    [...changes.keys()].every(f=>/^(site\.yaml|cover\.jpg|avatar\.)/.test(f))?5:3
  const pending=Number(await git('rev-list','--count','origin/main..HEAD'))
  const fingerprint=require('crypto').createHash('sha256').update(JSON.stringify([...changes])).digest('hex')
  return {counts,site,pending,categories,suggested:categories[suggested],fingerprint}
}
function url(){
  const site=require('yaml').parse(fs.readFileSync('site.yaml','utf8'))
  if(!/^https:\/\/[a-z0-9.-]+\/?$/i.test(site.url))throw Error('请检查 site.yaml 中的网站地址')
  return site.url.replace(/\/$/,'')
}
async function publish({category,reason,fingerprint}={}){
  if(busy)throw Error('正在发布，请稍候')
  const message=subject(category,reason)
  busy=true
  try{
    const site=url()
    if(!fs.existsSync('.git')||await git('branch','--show-current')!=='main'||
      await git('remote','get-url','--push','origin')!==remote)throw Error('请检查 main 分支和 GitHub 仓库地址')
    const before=await summary()
    if(before.fingerprint!==fingerprint)throw Error('文件列表已变化，请重新确认发布')
    if(!before.counts.some(Boolean)&&!before.site.some(Boolean)&&!before.pending)
      return {sha:await git('rev-parse','HEAD'),title:await git('log','-1','--format=%s'),site,unchanged:true}
    await run(process.execPath,['build.js'],{windowsHide:true,timeout:120000})
      .catch(e=>{throw Error('构建失败，未上传。'+(e.stderr||e.message).slice(0,350))})
    if((await summary()).fingerprint!==fingerprint)throw Error('构建期间文件列表已变化，请重新确认发布')
    await git('add','-A','--','.')
    const files=(await git('diff','--cached','--name-only','--no-renames','-z')).split('\0').filter(Boolean)
    if(files.length)await git('commit','-m',message)
    const sha=await git('rev-parse','HEAD')
    const title=await git('log','-1','--format=%s')
    const result=await git('push','--porcelain','-u','origin','main')
    return {sha,title,site,unchanged:result.includes('[up to date]')}
  }finally{busy=false}
}
async function status(sha){
  if(!/^[0-9a-f]{40}$/.test(sha))throw Error('版本号无效')
  const response=await fetch(url()+'/version.txt?t='+Date.now(),{signal:AbortSignal.timeout(6000),redirect:'error'})
  return {live:response.ok&&(await response.text()).trim()===sha}
}
module.exports={publish,status,summary,get busy(){return busy}}
