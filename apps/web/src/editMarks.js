// Edits are drawn outside the activation tile. Keep the same ink in WebGL and the legend.
export const markerStyles = {
  training:   {label:'训', name:'微调', color:'#baa2dc', sides:3},
  activation: {label:'调', name:'激活', color:'#e5ca79', sides:32},
  ablation:   {label:'零', name:'消融', color:'#eee9de', sides:4},
  connection: {label:'连', name:'连线', color:'#d990b5', sides:6},
  view:       {label:'看', name:'查看', color:'#b3b9c1', sides:8},
  tag:        {label:'签', name:'标签', color:'#c7af92', sides:5},
};
