import {useRef,useState} from 'react';

// A navigation entry describes a view; editing history records reversible operations.
export function useJournal(initial){
  const state=useRef({entries:initial?[initial]:[],index:initial?0:-1});
  const [,render]=useState(0);
  function move(index){state.current.index=index;render(n=>n+1);}
  function push(entry){
    const s=state.current;s.entries=s.entries.slice(0,s.index+1);s.entries.push(entry);
    if(s.entries.length>100)s.entries.shift();move(s.entries.length-1);
  }
  function insertAncestor(entry){
    const s=state.current;s.entries.splice(s.index+1,0,entry);move(s.index+1);
  }
  return {state:state.current,move,push,insertAncestor};
}
