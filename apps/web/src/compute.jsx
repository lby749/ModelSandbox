import React, {useEffect, useState} from 'react';
import {Panel} from './workbench';

const providers = {local:'本机', vm:'云 GPU 主机', colab:'Google Colab'};

export function ComputePanel({api, close, onOpenRun, lastJob}) {
  const [status, setStatus] = useState(null);
  const [error, setError] = useState('');
  const [testing, setTesting] = useState(false);
  const [port, setPort] = useState('18764');
  const [jobId,setJobId] = useState(lastJob || localStorage.getItem('ms-last-job') || '');
  const [job,setJob] = useState(null);
  useEffect(() => {
    let mounted = true;
    api('compute').then(info => { if (mounted) setStatus(info); })
      .catch(() => { if (mounted) setError('当前服务无法提供设备信息。请用新版服务打开此工作区。'); });
    return () => { mounted = false; };
  }, [api]);
  async function verify() {
    setTesting(true);
    try {
      const data = await api('compute?verify=true');
      setStatus(data); setError('');
    } catch (e) { setError(e.message); }
    finally { setTesting(false); }
  }
  const validPort = /^\d{1,5}$/.test(port) && Number(port)>0 && Number(port)<=65535;
  function openForward() {
    if (!validPort) return;
    if (window.chrome?.webview && window.modelSandboxCanAttach) window.chrome.webview.postMessage('connect-cloud:'+Number(port));
    else if (window.chrome?.webview) setError('当前桌面窗口使用旧启动器。请在浏览器打开下方地址，或用新版启动器连接。');
    else window.open('http://127.0.0.1:'+Number(port)+'/', '_blank', 'noopener');
  }
  const files = status ? '/api/compute/files/' : '/cloud/';
  return <Panel title="计算资源" close={close}>
    {status && <section>
      <h3>{providers[status.provider] || status.provider} · {status.selected || status.requested}</h3>
      <p>{status.platform} · PyTorch {status.torch}{status.cuda_build && ' · CUDA '+status.cuda_build}</p>
      {status.gpus.map(g => <p key={g.device}>{g.device} · {g.name} · {(g.total_bytes/2**30).toFixed(1)} GiB</p>)}
      {status.loaded_model && <p>已加载 {status.loaded_model.key} · 实际设备 {status.loaded_model.device} · {status.loaded_model.dtype}</p>}
      {status.verified && <p role="status">设备数值验证通过</p>}
      {status.error && <p role="alert">{status.error}</p>}
      <button disabled={testing} onClick={verify}>{testing?'正在验证…':'验证计算设备'}</button>
    </section>}
    {error && <p role="alert">{error}</p>}
    <section><h3>Google Colab</h3>
      <p>在 Colab 选择 GPU 运行时，打开笔记本并上传运行包。实际分配的显卡会显示在笔记本中，计算单元余额请在 Colab 的资源面板查看。</p>
      <p><a className="evidence-link" download href={files+'ModelSandbox-Colab.ipynb'}>下载 Colab 笔记本</a></p>
      <a className="evidence-link" download href={files+'ModelSandbox-Cloud.zip'}>下载云端运行包</a>
    </section>
    <section><h3>连接云 GPU 主机</h3>
      <p>在主机上解压运行包，按 cloud/README.md 启动服务。用 SSH 将云端端口转发到本机，再打开该工作区。</p>
      <label>本机转发端口<input inputMode="numeric" value={port} onChange={e=>setPort(e.target.value)} /></label>
      {validPort && <p><code>http://127.0.0.1:{Number(port)}/</code></p>}
      <button disabled={!validPort} onClick={openForward}>打开云工作区</button>
    </section>
    <section><h3>重新查看任务</h3>
      <label>当前工作区的任务编号<input value={jobId} onChange={e=>{setJobId(e.target.value.trim());setJob(null);}} /></label>
      <button disabled={!/^[a-f0-9]{32}$/.test(jobId)} onClick={async()=>{
        try { setJob(await api('jobs/'+jobId)); setError(''); }
        catch (e) { setJob(null); setError(e.message); }
      }}>查询状态</button>
      {job && <p role="status">{job.status} · {job.message}
        {job.result?.run && <button onClick={()=>onOpenRun(job.result.run)}>打开记录</button>}
      </p>}
    </section>
  </Panel>;
}
