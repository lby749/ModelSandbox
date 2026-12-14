import React, {useLayoutEffect, useRef} from 'react';

function visibleToken(text) {
  if (!text) return '␣';
  const label = text.replace(/\r\n|\r|\n/g, '↵').replace(/\t/g, '⇥');
  return /^ +$/.test(label) ? label.replace(/ /g, '␣') : label;
}

export function TokenReplay({record, position, onPick, onSeek, play, onPlay, speed, onSpeed}) {
  const list = useRef(null);
  const current = useRef(null);

  useLayoutEffect(() => {
    const box = list.current;
    const button = current.current;
    if (!box || !button) return;
    function revealCurrent() {
      const row = button.getBoundingClientRect();
      const top = box.getBoundingClientRect().top + box.clientTop;
      const bottom = top + box.clientHeight;
      if (row.top < top) box.scrollTop += row.top - top;
      else if (row.bottom > bottom) box.scrollTop += row.bottom - bottom;
    }
    revealCurrent();
    const observer = new ResizeObserver(revealCurrent);
    observer.observe(box);
    return () => observer.disconnect();
  }, [record.run, position]);

  return <footer className="token-replay">
    <h3>Token 回放 <small>{position + 1} / {record.ids.length}</small></h3>
    <div className="tokens" ref={list} role="group" aria-label="Token 列表">
      {record.tokens.map((text, index) => {
        const selected = index === position;
        const kind = index < record.prompt_length ? '输入' : '生成';
        return <button key={index} ref={selected ? current : null}
          aria-current={selected ? 'step' : undefined}
          className={[(selected && 'active'), (index === record.prompt_length && 'decode-start')].filter(Boolean).join(' ')}
          title={kind + ' · Token ' + index + ' · ID ' + record.ids[index] + '\n' + text}
          onClick={() => onPick(index)}>{visibleToken(text)}</button>;
      })}
    </div>
    <div className="transport" role="group" aria-label="回放控制">
      <button aria-label="上一个 Token" onClick={() => onSeek(Math.max(0, position - 1))}>‹</button>
      <button onClick={() => onPlay(play === -1 ? 0 : -1)}>{play === -1 ? '暂停倒放' : '倒放'}</button>
      <button onClick={() => onPlay(play === 1 ? 0 : 1)}>{play === 1 ? '暂停' : '播放'}</button>
      <button aria-label="下一个 Token" onClick={() => onSeek(Math.min(record.ids.length - 1, position + 1))}>›</button>
      <select aria-label="速度" value={speed} onChange={e => onSpeed(+e.target.value)}>
        {[0.1, 0.5, 1, 2, 4].map(value => <option key={value} value={value}>{value}×</option>)}
      </select>
      <a href={'/api/runs/' + record.run + '/export'}>导出记录 ↓</a>
    </div>
  </footer>;
}
