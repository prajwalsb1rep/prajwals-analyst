import React from 'react';
const paths:Record<string,React.ReactNode>={
  upload:<><path d="M12 16V3m-5 5 5-5 5 5"/><path d="M4 15v5h16v-5"/></>,
  file:<><path d="M6 3h8l4 4v14H6zM14 3v5h4"/><path d="M9 12h6m-6 4h6"/></>,
  overview:<><rect x="3" y="3" width="7" height="7" rx="1"/><rect x="14" y="3" width="7" height="7" rx="1"/><rect x="3" y="14" width="7" height="7" rx="1"/><rect x="14" y="14" width="7" height="7" rx="1"/></>,
  insights:<><path d="m12 2 2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5z"/></>,
  quality:<><path d="m12 3 8 3v6c0 5-8 9-8 9s-8-4-8-9V6z"/><path d="m8.5 12 2.5 2.5 4.5-5"/></>,
  arrow:<><path d="M5 12h14m-6-6 6 6-6 6"/></>,
  external:<><path d="M7 17 17 7M7 7h10v10"/></>,
  download:<><path d="M12 3v13m-5-5 5 5 5-5M4 17v4h16v-4"/></>,
  sun:<><circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5"/></>,
  moon:<path d="M20.5 14A8.5 8.5 0 0 1 10 3.5 8.5 8.5 0 1 0 20.5 14z"/>,
  check:<path d="m5 12 4 4L19 6"/>,
  plus:<path d="M12 5v14M5 12h14"/>,
  chart:<><path d="M3 3v18h18M7 16l4-5 4 2 5-7"/></>,
  close:<path d="m6 6 12 12M6 18 18 6"/>,
  chevron:<path d="m9 18 6-6-6-6"/>,
  expand:<><path d="M8 3H3v5m13-5h5v5M3 16v5h5m13-5v5h-5"/></>,
  database:<><ellipse cx="12" cy="5" rx="8" ry="3"/><path d="M4 5v7c0 4 16 4 16 0V5M4 12v7c0 4 16 4 16 0v-7"/></>,
  pulse:<path d="M2 12h5l3-8 4 16 3-8h5"/>
};export function Icon({name,size=18}:{name:string,size?:number}){return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.65" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]||paths.insights}</svg>}
