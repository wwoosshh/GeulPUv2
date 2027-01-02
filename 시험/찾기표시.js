// 모델 찾기의 저장소 표시(앱/web/app.js 의 fdSupport)를 GPU · 인터넷 없이 돌린다(시험/찾기표시.py 가 부른다 — node 가 있을 때).
// 고정 자료(시험/찾기표시경우.json)는 2026-10-30 조사(트렌딩 상위 200 저장소 — Hugging Face 메타데이터의 구조 · 매개변수 수 · 파일 이름과,
// 엔진의 모델 확인 · 분류로 낸 판정)와 엔진의 구조 목록(서버 --구조들). app.js 에서 fdSupport 와 그것이 부르는 함수만 떼어 돌린다
// (시험/디버거화면.js 와 같은 방법). 화면 문구(T)는 원문 그대로 돌려주는 대역으로.
//   node 시험/찾기표시.js <app.js> <찾기표시경우.json>
// 판정마다 허용하는 표시(k): 조사가 받는다고 본 저장소(accepted)는 ok · check(표시는 돌려 본 것이 아니라 규칙의 판단이라 check 도 된다),
// 받지 못하는 저장소는 어느 것도 ok 가 아니어야 한다 — 거짓 '실행됨'이 이 시험의 까닭(2026-10-30: 상위 50 의 '실행됨' 23 개 가운데 14 개가 거짓).
// 마지막 줄 "찾기 표시: 모두 통과 (N 저장소)"(종료 0) 또는 "찾기 표시: 틀림 N"(종료 1).
'use strict';
const fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const fx = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

function cut(start, endMark) {
  const a = src.indexOf(start);
  if (a < 0) throw new Error('app.js 에 없다: ' + start);
  const b = src.indexOf(endMark, a + start.length);
  if (b < 0) throw new Error('끝을 못 찾았다: ' + start);
  return src.slice(a, b + endMark.length);
}
const fn = name => cut(`function ${name}(`, '\n}\n');
const line = name => cut(`const ${name} = `, '\n');
const T = (s, ...v) => (typeof s === 'string' ? s : s.reduce((o, p, i) => o + p + (i < v.length ? v[i] : ''), ''));
const code = [cut('const fdChatLimit = ', ']);\n'), cut('const fdExpertUnsupported = ', ']);\n'), line('fdExpertMismatch'), line('fdChatLimitCount'), fn('fdBest'), line('devicesOfQuant'), line('quantFromName'), line('quantOk'), line('engArchs'), line('archOk'), line('cudaArch'), line('fdArch'), line('quantFamily'),
  cut('const quantOkFor = ', '\n};\n'), line('Q3OK'), line('L3OK'), line('inRange'), line('G3OK'), line('G3SMALL'), line('fdSmallG3'), line('G4E'), line('G4MOE'), line('fdG4E'), line('fdG4MoE'), cut('const fdQuantOk = ', '\n};\n'), cut('const NONCHAT = ', '];\n'), cut('const fdNonChat = ', '\n};\n'),
  line('fdSplit'), line('fdGgufFiles'), line('fdUD'), line('fdHard'), fn('fdSupport'), line('isBig'), line('fmtParams'), fn('quantOf')].join('\n');
const S = { st: { engine: { archs: fx.archs }, catalog: [] } };
const fdChecked = () => false;      // 앱 목록에서 돌려 본 저장소 — 고정 자료에는 없다
// eslint-disable-next-line no-new-func
const lib = new Function('T', 'S', 'fdChecked', 'catalogOf', 'fitOf', 'moeArch', code + '\nreturn { fdChatLimitCount, fdSupport, fdHard, isBig, fmtParams, quantOf, devicesOfQuant, fdBest };')(T, S, fdChecked, () => null, () => ({ k: 'ok' }), () => false);

// 조사의 판정 → 허용하는 표시. accepted 만 ok 를 허용한다. 조사의 check(크기 규칙으로 모름)보다 더 좁힌 표시(받는 파일 없음 · 분할 파일만 ·
// Gemma 4 변형)는 더 정확한 것이라 허용한다. 0.24.0 — 조사 때의 gemma4-PLE(E2B · E4B) · gemma4-MoE(26B-A4B)는 엔진이 k-양자화 파일을 받게 되어 없앴다
const ALLOWED = {
  accepted: ['ok', 'check'],
  check: ['check', 'quant', 'split', 'variant'],
  arch: ['arch'],
  size: ['size'],
  quant: ['quant', 'check'],
  'quant(UD-only, unverified)': ['check', 'quant'],
  'split-only': ['split', 'quant'],
  'no-arch': ['unknown'],
  'clip-arch': ['check', 'unknown', 'arch', 'quant'],
  nonllm: ['arch', 'task', 'unknown', 'quant', 'check'],      // check: Hugging Face 가 구조를 clip 으로 읽은 저장소에 모델 파일이 따로 있을 때
};
const counts = {}, bad = [];
const repeated = { path: 'Qwen3-0.6B-UD-IQ2_XXS.gguf', size: 234074816, lfs: { oid: '55e0d0b88ae021edf15d2f0cec5ab2c47552b6a5f388dfab869f1e67240263c3' } };
const revised = { ...repeated, lfs: { oid: '1'.repeat(64) } };
const q3 = { gguf: { architecture: 'qwen3', total: 600000000 } };
if (lib.fdBest([repeated], { k: 'check' }, q3) !== null || lib.fdBest([repeated, revised], { k: 'check' }, q3) !== revised) bad.push('반복 출력 파일의 추천 범위 오류');
for (const [path, oid] of [
  ['Qwen3-0.6B-UD-IQ1_S.gguf', 'fcb165efedaee2cfbdefe02bd3bbf22c80cfdb728915fbbe54fa809a8556710a'],
  ['Llama-3.2-1B-Instruct-UD-IQ1_S.gguf', '60f05b86eb901189dabd946cff4206656395316fcf85aa111d35545e21b0bc65'],
  ['Qwen3-0.6B-UD-IQ1_M.gguf', '7b3e7f1ba1b743d9f97c4c8fe926cf92b0ac1902cb4a99309fe58b3bdd30d33b'],
  ['Llama-3.2-1B-Instruct-UD-IQ1_M.gguf', '2296d5ce14318b1c7359e17ab8b86cd0ae93593dc4d98be9d267a60881e1a30c'],
]) {
  const model = path.startsWith('Llama') ? { gguf: { architecture: 'llama', total: 1230000000 } } : q3;
  const failed = { path, size: 300000000, lfs: { oid: oid.toUpperCase() } };
  const other = { ...failed, lfs: { oid: 'a'.repeat(64) } };
  if (lib.fdBest([failed], { k: 'check' }, model) !== null ||
      lib.fdBest([failed, other], { k: 'check' }, model) !== other) bad.push('대화 상한 파일의 추천 범위 오류 ' + path);
}
for (const [total, q, want] of [[1.28e9, 'Q8_0', 'check'], [1.28e9, 'Q4_K_M', 'check'],
                                [1.28e9, 'Q5_K_M', 'check'], [1.28e9, 'Q6_K', 'check'],
                                [1.28e9, 'IQ4_XS', 'check'], [0, 'Q8_0', 'check'],
                                [1.28e9, 'BF16', 'check'], [1.28e9, 'Q4_0', 'quant'],
                                [1.28e9, 'F16', 'quant'], [1.28e9, 'F32', 'quant'],
                                [32e9, 'Q8_0', 'check'], [32e9, 'IQ4_XS', 'check'], [32e9, 'Q4_K_M', 'check'],
                                [32e9, 'BF16', 'quant'], [33e9, 'Q4_K_M', 'quant']]) {
  const sup = lib.fdSupport({ gguf: { architecture: 'exaone4', total }, siblings: [{ rfilename: 'EXAONE-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push('exaone4 ' + total + ' ' + q + ' → ' + sup.k + ' (기대 ' + want + ')');
}
const phi = { gguf: { architecture: 'phi3', total: 3820000000 } };
for (const [total, q, want] of [[3820000000, 'IQ2_XS', 'check'], [3820000000, 'IQ2_XXS', 'check'],
                                [14660000000, 'IQ2_XS', 'check'], [14660000000, 'IQ2_XXS', 'quant'],
                                [3820000000, 'BF16', 'check'], [3820000000, 'F32', 'quant'], [14660000000, 'BF16', 'quant'],
                                [3836021856, 'Q4_0', 'check'], [3836021856, 'Q4_1', 'check'],
                                [7500000000, 'Q4_1', 'quant'], [14660000000, 'Q4_1', 'check']]) {
  const sup = lib.fdSupport({ gguf: { architecture: 'phi3', total }, siblings: [{ rfilename: 'phi-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push('Phi 후보 판정 오류 ' + total + ' ' + q);
}
if (lib.fdChatLimitCount(repeated) !== 3) bad.push('대화 상한 횟수 오류');
for (const [q, size, oid, count, stem = 'Phi-3-mini-4k-instruct'] of [
  ['IQ3_S', 1681797632, 'c4ba3323c0dab07ff1b06afa7a1d6425f24641432b7cc76c54bee70ebf99b95f', 0],
  ['IQ4_NL', 2176176128, 'fd02d9edfef4f59974214e7b69ee3288c543a1ab183d1bf092078976c99a0a01', 0],
  ['Q3_K_M', 1955475968, 'f8ace4cc331fd823d34f7f1ca064f2a85b0fcb4aa4b47b2955b772e46c1f98a4', 0],
  ['Q2_K', 1416203264, '72237d1e7c56abc777a2f4d1482f3eff4bcfc156566f226749bc47baa9608285', 2],
  ['IQ3_XS', 1625174528, '5cfe11a093ae14d266d62d6b61e8282db16bab02e9c542b85ef802b0831b686e', 1],
  ['IQ2_M', 1316393984, 'b70137825cfa42b3989dd702b0075487456af79013ecdcffdefb3b7b3628bb60', 1],
  ['IQ2_S', 1215730688, 'a85015320990c781fec3cd97e2ece05f733a44a1f7080e1e4e9437b617f0bf20', 2],
  ['IQ3_XXS', 1513001984, '32d55f2ccdbee8add38db4f836fdc3118e97abaf22089e23f371fef9ca4dfe63', 1],
  ['IQ2_XS', 1153035776, '795a96bf292be167f968d67c27d762cc73ea7795a8fdb3bada69fb4b4ae18c8f', 2],
  ['IQ2_XXS', 1042935296, '51e18a51b7892a057e44742f1dc4da8fbd71567c71d1ab102f4d23b1f33ada53', 3],
  ['IQ4_XS', 2059853088, 'bc4e2d58ea331ffded51fc237874306df2a711209ab0ec91dd57b49dfdb6e36a', 1, 'Phi-3.5-mini-instruct'],
  ['IQ2_XS', 4485317056, 'b6d2b06553e3eba1059b9ebbf38ea72d503f4ba27c2d64e96ea1fcbea7f7fe29', 0, 'phi-4'],
]) {
  const model = stem === 'phi-4' ? { gguf: { architecture: 'phi3', total: 14660000000 } } : phi;
  const file = { path: stem + '-' + q + '.gguf', size, lfs: { oid } };
  const updated = { ...file, lfs: { oid: 'b'.repeat(64) } };
  if (lib.fdChatLimitCount(file) !== count || lib.fdChatLimitCount(updated) ||
      lib.fdBest([file], { k: 'check' }, model) !== (count ? null : file) ||
      (count && lib.fdBest([file, updated], { k: 'check' }, model) !== updated))
    bad.push('Phi 대화 상한 안내와 추천 범위 오류 ' + q);
}
for (const q of ['Q4_1', 'IQ1_S', 'IQ1_M', 'IQ2_XXS', 'IQ2_M', 'IQ3_XXS', 'IQ3_M', 'Q2_K', 'Q3_K_M', 'IQ4_XS', 'IQ4_NL', 'MXFP4_MOE', 'Q8_K_P', 'Q8_K_XL', 'UD-Q8_K_XL', 'UD-IQ4_NL_XL', 'UD-IQ3_XXS']) {
  if (lib.devicesOfQuant(q) !== 'cuda') bad.push('CUDA 전용 표시 오류 ' + q);
}
if (lib.devicesOfQuant('Q4_K_M') !== 'k') bad.push('일반 K 장치 표시 오류');
for (const [quant, file_type, label] of [
  ['Q8_0', 'Q5_K_M', 'UD-Q5_K_M'], ['Q8_0', 'Q6_K', 'UD-Q6_K'],
  ['KI', 'Q3_K_M', 'UD-Q3_K_M'], ['KI', 'Q3_K_S', 'UD-Q3_K_S'],
  ['Q8_0', 'Q4_K_M', 'UD-Q4_K_XL'], ['Q8_0', 'Q5_K_M', 'UD-Q5_K_XL'], ['K', 'Q6_K', 'UD-Q6_K_XL'],
  ['K', 'Q4_K_M', 'Q4_K_L'], ['K', 'Q5_K_M', 'Q5_K_L'], ['K', 'Q6_K', 'Q6_K_L'],
  ['K', 'Q5_K_M', 'Q5_K_P'], ['K', 'Q6_K', 'Q6_K_P'], ['K', 'Q8_0', 'Q8_K_P'], ['K', 'Q8_0', 'UD-Q8_K_XL'],
  ['IQ4_NL', 'IQ4_NL', 'UD-IQ4_NL_XL'], ['KI', 'IQ3_S', 'UD-IQ3_S'], ['KI', 'IQ3_XXS', 'UD-IQ3_XXS'],
  ['KI', 'IQ4_XS', 'UD-IQ4_XS'], ['IQ4_NL', 'IQ4_NL', 'UD-IQ4_NL'], ['MXFP4_MOE', 'MXFP4_MOE', 'MXFP4_MOE'],
  ['IQ1_M', 'IQ1_S', 'UD-IQ1_S'], ['IQ1_S', 'IQ1_M', 'UD-IQ1_M'],
  ['IQ2_XS', 'IQ3_XXS', 'UD-IQ3_XXS'], ['IQ2_S', 'IQ2_M', 'UD-IQ2_M'],
  ['IQ2_XXS', 'IQ2_XXS', 'UD-IQ2_XXS'], ['Q2_K', 'Q2_K', 'UD-Q2_K_XL'], ['IQ3_XXS', 'Q3_K_M', 'UD-Q3_K_XL'],
]) {
  if (lib.quantOf({ path: 'model-' + label + '.gguf', shape: { quant, file_type } }) !== label) bad.push('UD 파일 형식 표시 오류 ' + label);
}
if (lib.quantOf({ path: 'model-UD-Q6_K_XL.gguf', shape: { quant: 'Q8_0', file_type: 'Q5_K_M' } }) !== 'Q5_K_M') bad.push('K_XL 머리 불일치');
if (lib.quantOf({ path: 'model-Q5_K_L.gguf', shape: { quant: 'K', file_type: 'Q4_K_M' } }) !== 'Q4_K_M') bad.push('K_L 머리 불일치');
if (lib.quantOf({ path: 'model-UD-IQ2_M.gguf', shape: { quant: 'Q2_K', file_type: 'Q2_K' } }) !== 'Q2_K') bad.push('잘못된 파일 이름 우선');
for (const file_type of ['Q3_K_M', 'Q4_K_M', 'Q5_K_M', 'Q6_K', 'Q8_0']) {
  if (lib.quantOf({ shape: { quant: 'Q8_0', file_type } }) !== file_type) bad.push('파일 형식 표시 오류 ' + file_type);
}
for (const [quant, file_type] of [['IQ1_M', 'IQ1_S'], ['IQ1_S', 'IQ1_M'], ['IQ2_XS', 'IQ3_XXS'], ['IQ3_XXS', 'Q3_K_M'], ['IQ2_S', 'IQ3_XXS'], ['IQ2_XS', 'IQ2_S'], ['IQ2_S', 'IQ2_M'], ['IQ4_NL', 'IQ2_M'], ['IQ3_XXS', 'IQ3_XS'], ['IQ4_NL', 'IQ3_XS'], ['IQ3_S', 'IQ3_M'], ['IQ4_NL', 'Q2_K'], ['IQ4_NL', 'Q3_K_M'], ['Q5_0', 'Q4_K_M'], ['Q5_1', 'Q5_K_M']]) {
  if (lib.quantOf({ shape: { quant, file_type } }) !== file_type) bad.push('혼합 파일 형식 표시 오류 ' + file_type);
}
for (const [name, file_type] of [['Q2_K_L', 'Q2_K'], ['Q3_K_XL', 'Q3_K_L']]) {
  const path = 'phi-4-' + name + '.gguf';
  if (lib.quantOf({ path, shape: { arch: 'phi3', quant: 'K', file_type } }) !== name ||
      lib.quantOf({ path, shape: { arch: 'phi3', quant: 'K', file_type: 'Q4_K_M' } }) !== 'Q4_K_M')
    bad.push('Phi-4 입출력 혼합 이름 오류 ' + name);
}
let shown = 0, falseOk = 0;
const rows = fx.rows.concat(fx.added || []);      // added: 조사 뒤에 더한 저장소(0.24.0 — Gemma 3)
for (const r of rows) {
  const m = { id: r.id, gguf: r.gguf, cardData: { pipeline_tag: r.pipeline_tag || null }, tags: r.tags || [], siblings: (r.files || []).map(f => ({ rfilename: f })) };
  const sup = lib.fdSupport(m);
  const c = counts[r.expect] || (counts[r.expect] = {});
  c[sup.k] = (c[sup.k] || 0) + 1;
  if (sup.k === 'ok' || sup.k === 'check') shown++;
  if (sup.k === 'ok' && r.expect !== 'accepted') falseOk++;
  const allow = ALLOWED[r.expect];
  if (!allow) { bad.push(`${r.id}: 모르는 판정 ${r.expect}`); continue; }
  if (!allow.includes(sup.k)) bad.push(`${r.id}: 판정 ${r.expect} → 표시 ${sup.k} (${sup.t})`);
}
for (const [architecture, total, want] of [['qwen3', 600000000, 'check'], ['qwen3moe', 30532122624, 'quant']]) {
  const sup = lib.fdSupport({ gguf: { architecture, total }, siblings: [{ rfilename: 'model-Q3_K_M.gguf' }] });
  if (sup.k !== want) bad.push(architecture + ' Q3_K_M → ' + sup.k);
}
for (const [architecture, total, want] of [['qwen2', 494000000, 'check'], ['qwen2', 1540000000, 'check'], ['llama', 1230000000, 'check'], ['qwen3', 600000000, 'check'], ['qwen3moe', 30500000000, 'quant']]) {
  const sup = lib.fdSupport({ gguf: { architecture, total }, siblings: [{ rfilename: 'model-Q2_K.gguf' }] });
  if (sup.k !== want) bad.push(architecture + ' Q2_K → ' + sup.k);
}
for (const [architecture, total] of [['qwen2', 1540000000], ['llama', 1230000000], ['qwen3', 600000000], ['qwen3moe', 30500000000]]) {
  for (const q of ['IQ3_M', 'IQ3_S', 'IQ3_XS', 'IQ3_XXS', 'IQ2_M', 'IQ2_S', 'IQ2_XS', 'IQ2_XXS', 'IQ4_NL', 'IQ1_S', 'IQ1_M']) {
    const sup = lib.fdSupport({ gguf: { architecture, total }, siblings: [{ rfilename: 'model-' + q + '.gguf' }] });
    const want = architecture !== 'qwen3moe' ? 'check' : 'quant';
    if (sup.k !== want) bad.push(architecture + ' ' + q + ' → ' + sup.k);
  }
}
for (const [architecture, q, want] of [
  ['phi3', 'F16', 'check'], ['phi3', 'IQ4_XS', 'check'], ['phi3', 'BF16', 'quant'], ['phi3', 'F32', 'quant'],
  ['phi3', 'Q2_K', 'check'], ['phi3', 'IQ3_M', 'check'], ['phi3', 'IQ3_XS', 'check'],
  ['phi3', 'IQ3_XXS', 'check'], ['phi3', 'IQ4_NL', 'check'], ['phi3', 'IQ2_M', 'check'],
  ['phi3', 'IQ2_S', 'check'], ['phi3', 'IQ2_XS', 'check'], ['phi3', 'IQ2_XXS', 'quant'],
  ['phi3', 'Q4_K_L', 'check'], ['phi3', 'Q5_K_L', 'check'], ['phi3', 'Q6_K_L', 'check'],
  ['phi3', 'Q2_K_L', 'check'], ['phi3', 'Q3_K_XL', 'check'], ['qwen3', 'Q2_K_L', 'quant'],
  ['phi3', 'Q4_K_M', 'check'], ['phi3', 'Q8_0', 'check'], ['phi3', 'Q3_K_M', 'check'], ['phi3', 'Q4_0', 'check'], ['phi3', 'Q4_1', 'quant'],
  ['qwen35moe', 'Q3_K_M', 'check'], ['qwen35moe', 'Q3_K_S', 'check'], ['qwen35moe', 'UD-Q3_K_XL', 'check'],
  ['qwen35moe', 'UD-Q3_K_S', 'check'], ['qwen35moe', 'UD-Q3_K_M', 'check'], ['qwen35moe', 'Q3_K_L', 'quant'],
  ['qwen3', 'UD-Q3_K_XL', 'check'], ['qwen3moe', 'UD-Q3_K_XL', 'quant'],
  ['qwen35moe', 'UD-IQ2_M', 'check'], ['qwen35moe', 'UD-IQ2_XXS', 'check'], ['qwen35moe', 'UD-IQ1_M', 'check'],
  ['qwen35moe', 'UD-Q2_K_XL', 'check'], ['qwen35moe', 'Q2_K', 'quant'], ['qwen35moe', 'IQ1_S', 'quant'],
  ['qwen35moe', 'IQ2_XS', 'quant'], ['qwen3', 'UD-Q2_K_XL', 'check'], ['qwen3moe', 'UD-Q2_K_XL', 'quant'],
  ['qwen35moe', 'UD-IQ4_NL', 'check'], ['qwen35moe', 'UD-IQ4_NL_XL', 'check'],
  ['qwen35moe', 'UD-IQ3_S', 'check'], ['qwen35moe', 'UD-IQ3_XXS', 'check'],
  ['qwen35moe', 'IQ2_S', 'quant'], ['qwen35moe', 'IQ3_M', 'quant'], ['qwen35', 'UD-IQ4_NL', 'quant'],
  ['qwen35moe', 'MXFP4_MOE', 'check'], ['qwen35moe', 'IQ4_XS', 'check'], ['qwen35', 'MXFP4_MOE', 'quant'],
  // Saluki는 파일 이름만으로 층별 형식을 알 수 없다. 받기 전에 머리로 판정한다.
  ['qwen35', 'IQ2-mix', 'check'], ['qwen35', 'IQ2-mix-MTP', 'check'], ['qwen35', 'IQ2-mix-MTP-abliterated', 'check'],
  ['qwen35', 'Q4_K_L', 'check'], ['qwen35', 'Q5_K_L', 'check'], ['qwen35moe', 'Q6_K_L', 'check'],
  ['qwen3moe', 'Q4_K_L', 'quant'], ['qwen3', 'Q5_K_L', 'quant'],
  ['qwen35moe', 'Q5_K_P', 'check'], ['qwen35moe', 'Q6_K_P', 'check'], ['qwen35moe', 'Q8_K_P', 'check'],
  ['qwen35moe', 'UD-Q4_K_XL', 'check'], ['qwen35moe', 'UD-Q5_K_XL', 'check'], ['qwen35moe', 'UD-Q6_K_XL', 'check'],
  ['qwen35moe', 'UD-Q8_K_XL', 'check'], ['qwen35', 'UD-Q8_K_XL', 'quant'], ['qwen3moe', 'UD-Q8_K_XL', 'quant'],
  ['qwen35moe', 'UD-Q5_K_M', 'check'], ['qwen35', 'Q8_K_P', 'check'], ['qwen35', 'Q5_K_P', 'check'], ['qwen3moe', 'Q8_K_P', 'quant'],
]) {
  const sup = lib.fdSupport({ gguf: { architecture, total: 35e9 }, siblings: [{ rfilename: 'model-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push(architecture + ' ' + q + ' → ' + sup.k + ' (기대 ' + want + ')');
}
// 각 단일 파일은 이름만 보면 머리를 확인할 후보지만, 검사에서 거부된 원본은 추천하지 않는다.
const ornith = rows.find(r => r.id === 'unsloth/Ornith-1.5-122B-GGUF');
const rejected = [
  ['Ornith-1.5-122B-UD-IQ1_M.gguf', 40356745472, '4715a8d5b5030a9c80ba53792a905f2d356bfcaaec67127ca995932f48c3fd00'],
  ['Ornith-1.5-122B-UD-IQ2_XXS.gguf', 41967395072, '0497778d4f7f5008dec2d4b102183a699faf8433d0102dd143e86f9db13a3adc'],
  ['Ornith-1.5-122B-UD-IQ3_XXS.gguf', 49515667712, '027a9a480e8bcc6079fcf834e368467a169953561fb4b98dc9528d6185c8a438'],
  ['Ornith-1.5-122B-UD-Q2_K_XL.gguf', 44533952768, '93fb32cfb1c31b34df426b4a41d961bdaffcddbbd217d850262136cf3689ba66'],
];
for (const [path, size, oid] of rejected) {
  const unsupported = { path, size, lfs: { oid: oid.toUpperCase() } };
  const updated = { ...unsupported, lfs: { oid: '1'.repeat(64) } };
  if (lib.fdBest([unsupported], { k: 'check' }, ornith) !== null ||
      lib.fdBest([unsupported, updated], { k: 'check' }, ornith) !== updated) bad.push('Ornith 전문가 형식 추천 오류 ' + path);
}
const rest = ornith.files.filter(f => !rejected.some(([path]) => f === path));
for (const [files, want] of [[ornith.files, 'check'], [rest, 'split'], ...rejected.map(([path]) => [[path], 'check'])]) {
  const sup = lib.fdSupport({ gguf: ornith.gguf, siblings: files.map(rfilename => ({ rfilename })) });
  if (sup.k !== want) bad.push('Ornith 단일 파일 구분 오류 ' + sup.k + ' 기대 ' + want);
}
for (const [total, q, want] of [[20914757184, 'MXFP4', 'check'], [20914757184, 'Q8_0', 'check'],
                                [20914757184, 'Q4_K_M', 'check'], [20914757184, 'Q4_K_S', 'quant'],
                                [20914757184, 'Q5_K_M', 'quant'], [117e9, 'MXFP4', 'size']]) {
  const sup = lib.fdSupport({ gguf: { architecture: 'gpt-oss', total }, siblings: [{ rfilename: 'gpt-oss-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push('gpt-oss ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
}
// Granite에서는 Q4_K_M 이외의 K 양자화를 미리 추천하지 않는다.
for (const [arch, q, want] of [['granite', 'Q4_K_M', 'check'], ['granite', 'Q8_0', 'check'], ['granite', 'Q5_K_M', 'quant'],
                               ['granite', 'Q4_K_S', 'quant'], ['granite', 'F16', 'quant'], ['granitemoe', 'Q4_K_M', 'arch']]) {
  const sup = lib.fdSupport({ gguf: { architecture: arch, total: 8170864640 }, siblings: [{ rfilename: 'granite-3.3-8b-instruct-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push(arch + ' ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
}
// 8B-A1B 파일은 이름과 크기가 맞아도 전문가 행렬과 층 배치를 머리에서 확인한다.
for (const [total, q, want] of [[8467856832, 'Q4_K_M', 'check'], [8467856832, 'Q8_0', 'check'],
                                [8467856832, 'Q4_K_S', 'quant'], [8467856832, 'Q5_K_M', 'quant'],
                                [8467856832, 'IQ4_XS', 'quant'], [23971587712, 'Q8_0', 'size'], [0, 'Q8_0', 'check']]) {
  const sup = lib.fdSupport({ gguf: { architecture: 'lfm2moe', total }, siblings: [{ rfilename: 'LFM2.5-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push('lfm2moe ' + total + ' ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
}
for (const [arch, q, want] of [['lfm3', 'Q4_K_M', 'check'], ['lfm3', 'Q8_0', 'check'], ['lfm3', 'Q5_K_M', 'quant'],
                               ['lfm3', 'Q4_K_S', 'quant'], ['lfm3', 'F16', 'quant'], ['lfm3moe', 'Q4_K_M', 'arch']]) {
  const sup = lib.fdSupport({ gguf: { architecture: arch, total: 1700000000 }, siblings: [{ rfilename: 'LFM3-1.7B-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push(arch + ' ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
}
for (const [total, q, want] of [[4100000000, 'Q4_K_M', 'check'], [4450000000, 'Q4_K_M', 'check'],
                                 [4100000000, 'Q4_K_S', 'quant'], [4450000000, 'Q8_0', 'quant'],
                                 [12000000000, 'Q4_K_M', 'size']]) {
  const sup = lib.fdSupport({ gguf: { architecture: 'spark2_5', total }, siblings: [{ rfilename: 'Spark-X2.5-4B-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push('spark2_5 ' + total + ' ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
}
// LFM2 일반 모델도 KV 배열, 합성곱 및 낱말표 공유를 확인해야 한다. MoE는 별개다.
for (const [arch, q, want] of [['lfm2', 'Q4_K_M', 'check'], ['lfm2', 'Q8_0', 'check'], ['lfm2', 'Q5_K_M', 'check'],
                               ['lfm2', 'IQ4_XS', 'quant'], ['lfm2', 'Q4_0', 'quant'], ['lfm2', 'F16', 'quant'],
                               ['lfm2moe', 'Q4_K_M', 'size']]) {
  const sup = lib.fdSupport({ gguf: { architecture: arch, total: 1170340608 }, siblings: [{ rfilename: 'LFM2.5-1.2B-Instruct-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push(arch + ' ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
}
// Gemma 2 — 파일 이름만으로 두 캡과 행렬별 형식을 확정하지 않는다.
for (const [q, want] of [['Q4_K_M', 'check'], ['Q5_K_M', 'check'], ['Q6_K', 'check'], ['Q8_0', 'check'],
                         ['Q4_0', 'quant'], ['IQ4_XS', 'quant'], ['F16', 'quant']]) {
  const sup = lib.fdSupport({ gguf: { architecture: 'gemma2', total: 2614341888 }, siblings: [{ rfilename: 'gemma-2-2b-it-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push('gemma2 ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
}
// 작은 Gemma 3 의 k-양자화 파일은 이름으로 혼합 형식을 알 수 없어 엔진이 머리에서 가른다.
for (const total of [268098176, 999885952]) {
  for (const [q, want] of [['Q4_K_M', 'check'], ['Q6_K', 'check'], ['Q5_K_M', 'check'], ['IQ4_XS', 'check'], ['IQ4_NL', 'quant'], ['Q8_0', 'ok'], ['BF16', 'ok']]) {
    const sup = lib.fdSupport({ gguf: { architecture: 'gemma3', total }, siblings: [{ rfilename: 'gemma-3-' + q + '.gguf' }] });
    if (sup.k !== want) bad.push('gemma3 ' + total + ' ' + q + ': ' + sup.k + ' (기대 ' + want + ')');
  }
}
if (lib.fdSupport({ gguf: { architecture: 'gemma3', total: 3880263168 }, siblings: [{ rfilename: 'gemma-3-4b-IQ4_XS.gguf' }] }).k !== 'quant') {
  bad.push('gemma3 4B IQ4_XS — 작은 혼합 파일과 구별해야 한다');
}
// Gemma 4 일반 Q4_0과 실수 파일은 낱말표와 층 행렬을 검사해야 확정할 수 있다.
for (const [total, q, want] of [
  [11907350576, 'Q4_0', 'check'], [11907350576, 'Q4_1', 'quant'],
  [4647450147, 'BF16', 'check'], [7518069290, 'F16', 'check'],
  [4647450147, 'Q4_0', 'check'], [4647450147, 'Q8_0', 'check'], [7518069290, 'Q8_0', 'check'],
  [7518069290, 'Q4_1', 'quant'], [25200000000, 'BF16', 'check'], [25200000000, 'Q8_0', 'check'],
  [25200000000, 'UD-IQ4_NL', 'check'], [25200000000, 'MXFP4_MOE', 'check'],
  [4647450147, 'IQ4_NL', 'quant'], [7518069290, 'MXFP4_MOE', 'quant'],
  [11907350576, 'IQ4_NL', 'quant'], [31000000000, 'MXFP4_MOE', 'quant'],
  [25200000000, 'Q4_0', 'check'], [25200000000, 'Q4_1', 'quant'],
]) {
  const sup = lib.fdSupport({ gguf: { architecture: 'gemma4', total }, siblings: [{ rfilename: 'gemma-4-' + q + '.gguf' }] });
  if (sup.k !== want) bad.push('gemma4 ' + total + ' ' + q + ' → ' + sup.k + ' (기대 ' + want + ')');
}
// E2B · E4B · 26B-A4B는 QAT · Q8_0 · 실수 파일도 빼야 남는 것이 모두 미지원 형식이다.
for (const r of rows.filter(x => x.gguf && x.gguf.architecture === 'gemma4' && ((x.gguf.total > 4.5e9 && x.gguf.total < 7.65e9) || (x.gguf.total > 20e9 && x.gguf.total < 28e9)))) {
  const files = (r.files || []).filter(f => !/Q[456]_K/i.test(f) && !/(F16|F32|Q4_0|Q8_0)/i.test(f) && !(r.gguf.total > 20e9 && /IQ4_NL|MXFP4_MOE/i.test(f)));
  const sup = lib.fdSupport({ id: r.id, gguf: r.gguf, cardData: { pipeline_tag: r.pipeline_tag || null }, tags: r.tags || [], siblings: files.map(f => ({ rfilename: f })) });
  // 남은 모델 파일(투영기 · MTP 초안 등은 모델 파일이 아니다 — 앱의 fdGgufFiles 와 같은 거르기)이 있을 때만
  const model = files.filter(f => !/mmproj|imatrix|-lora\.gguf$|-vocab\.gguf$|(^|\/)mtp-/i.test(f));
  if (model.length && sup.k !== 'quant') bad.push(`${r.id}: 검사 가능한 형식을 뺐는데 표시 ${sup.k} (${sup.t})`);
}
// 매개변수 수의 표시와 그것으로 하는 메모리 어림(10B 이상이면 크게): 1B 미만은 'M' 으로 적히고 큰 모델로 어림하지 않는다
for (const [p, want, big] of [[268098176, '268M', false], [999885952, '1.0B', false], [3880263168, '3.9B', false], [11766034176, '12B', true]]) {
  const t = lib.fmtParams(p);
  if (t !== want || lib.isBig({ params: t, id: '' }) !== big) bad.push(`매개변수 ${p}: 표시 ${t}(기대 ${want}) · 큰 모델 어림 ${lib.isBig({ params: t, id: '' })}(기대 ${big})`);
}
for (const [e, c] of Object.entries(counts)) console.log(`${e.padEnd(28)} ${Object.entries(c).map(([k, n]) => `${k} ${n}`).join(' · ')}`);
console.log(`기본 목록(ok · check)에 보이는 저장소 ${shown} / ${rows.length}, 받지 못하는 저장소의 거짓 '실행 가능' ${falseOk}`);
for (const b of bad) console.log('틀림  ' + b);
if (bad.length) { console.log(`찾기 표시: 틀림 ${bad.length}`); process.exit(1); }
console.log(`찾기 표시: 모두 통과 (${rows.length} 저장소)`);
