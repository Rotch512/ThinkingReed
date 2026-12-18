const fs=require('fs')
const {execFile}=require('child_process')
const file='analytics.local.json'

// Pass secrets through stdin only. Windows DPAPI binds the ciphertext to this user.
function protect(value,decrypt=false){
  const script='[void][Reflection.Assembly]::LoadWithPartialName("System.Security");$s=[Console]::In.ReadToEnd();'+(decrypt
    ? '[Console]::Write([Text.Encoding]::UTF8.GetString([Security.Cryptography.ProtectedData]::Unprotect([Convert]::FromBase64String($s),$null,"CurrentUser")))'
    : '[Console]::Write([Convert]::ToBase64String([Security.Cryptography.ProtectedData]::Protect([Text.Encoding]::UTF8.GetBytes($s),$null,"CurrentUser")))')
  return new Promise((resolve,reject)=>{
    const fail=()=>reject(Error('Windows 凭证加解密失败，请重新连接'))
    const child=execFile('powershell.exe',['-NoProfile','-NonInteractive','-Command',script],
      {windowsHide:true,timeout:10000},(err,out)=>err||!out?fail():resolve(out))
    child.stdin.on('error',fail)
    child.stdin.end(value)
  })
}

async function report(account,token,host,days){
  const date=i=>new Date(now-i*86400000).toISOString().slice(0,10)
  const now=Date.now(),dates=Array.from({length:days},(_,i)=>date(days-i-1))
  const filter='filter:{date_geq:$start,date_leq:$end,requestHost:$host}'
  const query=`query($account:String!,$start:Date!,$end:Date!,$host:String!){
    viewer { accounts(filter:{accountTag:$account}){
      daily:rumPageloadEventsAdaptiveGroups(limit:31,${filter}){dimensions{date} count sum{visits}}
      paths:rumPageloadEventsAdaptiveGroups(limit:1000,${filter},orderBy:[count_DESC]){dimensions{requestPath} count}
      countries:rumPageloadEventsAdaptiveGroups(limit:10,${filter},orderBy:[count_DESC]){dimensions{countryName} count}
    }}
  }`
  let res,data
  try{
    res=await fetch('https://api.cloudflare.com/client/v4/graphql',{
      method:'POST',redirect:'error',signal:AbortSignal.timeout(18000),
      headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'},
      body:JSON.stringify({query,variables:{account,host,start:dates[0],end:dates.at(-1)}})
    })
    data=await res.json()
  }catch{throw Error('无法连接 Cloudflare，请检查网络后重试')}
  if(res.status===429)throw Error('查询频繁，请稍后刷新')
  const result=data.data?.viewer?.accounts?.[0]
  const issue=data.errors?.[0]?.message||''
  if(/duration|time range|date range|time window/i.test(issue))throw Error('查询范围超出限制，请缩短统计周期')
  if(/unknown field|syntax error|cannot query|invalid type/i.test(issue))throw Error('Cloudflare 查询字段不兼容，请检查统计接口')
  if(!res.ok||data.errors?.length||!result?.daily||!result.paths||!result.countries)
    throw Error('查询失败，请核对 Account ID、只读令牌及 Account Analytics 读取权限')
  const daily=dates.map(date=>{
    const row=result.daily.find(r=>r.dimensions.date===date)
    return {date,views:row?.count||0,visits:row?.sum.visits||0}
  })
  return {daily,paths:result.paths.map(r=>[r.dimensions.requestPath,r.count]),
    countries:result.countries.map(r=>[r.dimensions.countryName,r.count])}
}

module.exports=async function analytics(d,host){
  const saved=fs.existsSync(file)?JSON.parse(fs.readFileSync(file,'utf8')):{}
  const account=(d.account??saved.account??'').trim()
  if(d.disconnect){
    fs.writeFileSync(file,JSON.stringify({account:saved.account}))
    return {account:saved.account,host}
  }
  const connecting=typeof d.token==='string'
  if(!connecting&&!saved.encrypted)return {account,host}
  if(!/^[a-f0-9]{32}$/i.test(account)||(!connecting&&account!==saved.account))throw Error('请核对 Account ID')
  const token=connecting?d.token.trim():await protect(saved.encrypted,true)
  if(!/^[a-zA-Z0-9_-]{35,256}$/.test(token))throw Error('请填写只读 API Token，不能使用网页采集标识')
  const stats=await report(account,token,host,[1,7,30].includes(d.days)?d.days:7)
  if(connecting)fs.writeFileSync(file,JSON.stringify({account,encrypted:await protect(token)}))
  return {account,host,...stats}
}
