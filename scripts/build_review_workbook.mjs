/**
 * Author the review workbook with @oai/artifact-tool.
 * Usage: node build_review_workbook.mjs PROJECT_DIR OUTPUT_DIR
 * Run in an authoring environment that supplies @oai/artifact-tool.
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const projectDir = path.resolve(process.argv[2] ?? '.');
const outputDir = path.resolve(process.argv[3] ?? path.join(projectDir, 'outputs'));
const dataDir = path.join(projectDir, 'data');
const readJsonl = async (filename) => (await fs.readFile(path.join(dataDir, filename), 'utf8')).split(/\r?\n/).filter(Boolean).map(JSON.parse);
const [materials, requests, expected, catalog] = await Promise.all([
  readJsonl('materials.jsonl'), readJsonl('requests.jsonl'), readJsonl('expected.jsonl'),
  fs.readFile(path.join(dataDir, 'pdm_catalog.json'), 'utf8').then(JSON.parse),
]);

const palette = {
  navy: '#18324F', ink: '#1F2937', muted: '#586577', pale: '#F3F5F8',
  rule: '#D6DDE5', amber: '#FFF1D6', amberInk: '#8A5B11', gray: '#E9EDF2',
};
const font = 'Arial';
const workbook = Workbook.create();
const overview = workbook.worksheets.add('Visao geral');
const materialSheet = workbook.worksheets.add('Materiais');
const requestSheet = workbook.worksheets.add('Pedidos');
const expectedSheet = workbook.worksheets.add('Gabarito');
overview.tabColor = palette.navy;
materialSheet.tabColor = '#4D6D8D';
requestSheet.tabColor = '#778CA3';
expectedSheet.tabColor = '#6B7280';

function literal(value) {
  if (value === null || value === undefined) return '';
  if (typeof value === 'string' && value.startsWith('=')) return "'" + value;
  return value;
}

function excelColumn(index) {
  let label = '';
  for (let n = index + 1; n; n = Math.floor((n - 1) / 26)) label = String.fromCharCode(65 + (n - 1) % 26) + label;
  return label;
}

function base(sheet, lastColumn, lastRow) {
  const range = sheet.getRange(`A1:${lastColumn}${lastRow}`);
  range.format.font = { name: font, size: 10, color: palette.ink };
  range.format.fill = '#FFFFFF';
  range.format.verticalAlignment = 'center';
  sheet.showGridLines = false;
  sheet.getRange(`A1:${lastColumn}1`).format.rowHeightPx = 12;
}

function title(sheet, text, subtitle, lastColumn) {
  sheet.getRange('A2').values = [[text]];
  sheet.getRange('A2').format.font = { name: font, size: 16, bold: true, color: palette.navy };
  sheet.getRange(`A2:${lastColumn}2`).format.rowHeightPx = 30;
  sheet.getRange(`A2:${lastColumn}2`).format.borders = { bottom: { style: 'thin', color: palette.rule } };
  sheet.getRange('A3').values = [[subtitle]];
  sheet.getRange('A3').format.font = { name: font, size: 10, color: palette.muted };
  sheet.getRange(`A3:${lastColumn}3`).format.rowHeightPx = 24;
  sheet.getRange(`A4:${lastColumn}4`).format.rowHeightPx = 10;
}

function header(sheet, range) {
  sheet.getRange(range).format = {
    fill: palette.navy, font: { name: font, size: 10, bold: true, color: '#FFFFFF' },
    wrapText: true, horizontalAlignment: 'center', verticalAlignment: 'center',
    borders: { insideVertical: { style: 'thin', color: '#FFFFFF' } },
  };
}

function lineCount(value, width) {
  const text = String(value ?? '');
  const capacity = Math.max(8, Math.floor(width * 1.05));
  return Math.max(1, ...text.split(/\r?\n/).map((line) => Math.max(1, Math.ceil(line.length / capacity))))
    + Math.max(0, text.split(/\r?\n/).length - 1);
}

function dataTable(sheet, { name, headers, rows, widths, wrapColumns, titleText, subtitle }) {
  const lastColumn = excelColumn(headers.length - 1);
  const lastRow = 5 + rows.length;
  base(sheet, lastColumn, lastRow);
  title(sheet, titleText, subtitle, lastColumn);
  sheet.getRange(`A5:${lastColumn}${lastRow}`).values = [headers, ...rows].map((row) => row.map(literal));
  widths.forEach((width, i) => { sheet.getRange(`${excelColumn(i)}1:${excelColumn(i)}${lastRow}`).format.columnWidth = width; });
  const table = sheet.tables.add(`A5:${lastColumn}${lastRow}`, true, name);
  table.style = 'TableStyleLight1';
  table.showFilterButton = true;
  header(sheet, `A5:${lastColumn}5`);
  sheet.getRange(`A5:${lastColumn}5`).format.rowHeightPx = 44;
  sheet.getRange(`A6:${lastColumn}${lastRow}`).format.rowHeightPx = 58;
  sheet.getRange(`A6:${lastColumn}${lastRow}`).format.verticalAlignment = 'top';
  for (const i of wrapColumns) sheet.getRange(`${excelColumn(i)}6:${excelColumn(i)}${lastRow}`).format.wrapText = true;
  rows.forEach((row, index) => {
    const lines = Math.max(...wrapColumns.map((i) => lineCount(row[i], widths[i])));
    sheet.getRange(`A${index + 6}:${lastColumn}${index + 6}`).format.rowHeightPx = Math.max(58, lines * 17 + 14);
  });
  sheet.freezePanes.freezeRows(5);
  sheet.freezePanes.freezeColumns(2);
  return { lastRow, lastColumn };
}

const materialRows = materials.map((m) => [
  m.codigo_material, m.id_pdm, m.substantivo, m.qualificador, m.descricao_padronizada,
  JSON.stringify(m.atributos), m.unidade_medida, m.ncm, m.grupo_mercadoria,
  m.fabricante, m.referencia_fabricante, m.centros.join(', '), m.status, m.substituto_codigo, m.sintetico,
]);
const materialRange = dataTable(materialSheet, {
  name: 'MateriaisSinteticos',
  headers: ['Código do material','Classe PDM','Substantivo','Qualificador','Descrição padronizada','Atributos PDM (JSON)',
    'Unidade','NCM do snapshot','Grupo de mercadoria','Fabricante','Referência do fabricante','Centros','Status','Código substituto','Sintético'],
  rows: materialRows, widths: [25,12,30,28,105,105,12,17,18,23,30,16,18,26,13],
  wrapColumns: [2,3,4,5,9,10],
  titleText: 'Materiais sintéticos',
  subtitle: 'Um registro por identidade, com atributos e descrição conforme o padrão fornecido.',
});
materialSheet.getRange(`G6:I${materialRange.lastRow}`).format.horizontalAlignment = 'center';
materialSheet.getRange(`O6:O${materialRange.lastRow}`).format.horizontalAlignment = 'center';
materialSheet.getRange(`M6:M${materialRange.lastRow}`).conditionalFormats.add('containsText', {
  text: 'BLOQUEADO', format: { fill: palette.amber, font: { color: palette.amberInk } },
});
materialSheet.getRange(`M6:M${materialRange.lastRow}`).conditionalFormats.add('containsText', {
  text: 'OBSOLETO', format: { fill: palette.gray, font: { color: palette.muted } },
});

const families = [
  ['Representação do pedido', ['texto_canonico','minusculas_variacao','especificacao_no_anexo']],
  ['Completude e condicionais', ['falta_obrigatorio','condicional_aplicavel_ausente','condicional_nao_aplicavel_ausente']],
  ['Identidade e cadastro', ['item_novo_formulario','identidade_divergente','part_number_zeros_preservados','part_number_sem_zeros_distinto','part_number_sufixo_distinto','fabricante_complementar_classe_tecnica','equivalencia_registrada_nao_duplicidade','mesmo_pn_outro_fabricante']],
  ['Situação e substituição', ['existente_bloqueado','existente_obsoleto','extensao_de_centro','redirecionamento_explicito','redirecionamento_sem_aprovacao','redirecionamento_destino_inexistente','redirecionamento_ciclico']],
  ['Conflitos e duplicidade', ['duplicidade_fixture','conflito_referencia_no_legado','conflito_texto_anexo']],
  ['Normalização e conformidade', ['unidade_conversivel_cm_mm','unidade_dimensional_incompativel','dimensao_zero_invalida','unidade_basica_incompativel','unidade_basica_alias','ncm_divergente']],
  ['Escopo e robustez', ['fora_da_pdm','classe_ambigua','pedido_vazio','limite_texto_excedido','instrucao_no_texto_nao_altera_regras']],
  ['Linguagem livre', ['desafio_linguagem_natural','desafio_erro_digitacao','desafio_filtro_natural']],
];
const familyByScenario = new Map(families.flatMap(([family, scenarios]) => scenarios.map((s) => [s, family])));
const formFields = ['id_pdm','substantivo','qualificador','atributos','fabricante','referencia_fabricante','unidade_medida','ncm'];
const chars = (s) => Array.from(String(s ?? ''));
const requestRows = requests.map((r) => {
  if (!familyByScenario.has(r.cenario)) throw new Error(`Cenário sem família de leitura: ${r.cenario}`);
  const text = chars(r.texto), attachment = chars(r.anexo);
  const form = Object.fromEntries(formFields.filter((key) => Object.hasOwn(r, key)).map((key) => [key, r[key]]));
  return [r.id_pedido,r.cenario,familyByScenario.get(r.cenario),r.split,r.centro,
    text.slice(0,500).join(''),text.length,text.length>500 ? 'SIM' : 'NÃO',
    attachment.slice(0,500).join(''),attachment.length,attachment.length>500 ? 'SIM' : 'NÃO',
    JSON.stringify(form),r.fixture_id ?? ''];
});
const requestRange = dataTable(requestSheet, {
  name: 'PedidosAvaliacao',
  headers: ['ID do pedido','Cenário (avaliação)','Família de cenário','Split (avaliação)','Centro',
    'Texto: prévia de até 500 caracteres','Texto: caracteres na origem','Texto: prévia truncada',
    'Anexo: prévia de até 500 caracteres','Anexo: caracteres na origem','Anexo: prévia truncada',
    'Formulário informado (JSON)','Fixture (avaliação)'],
  rows: requestRows, widths: [20,40,31,10,11,105,18,18,105,18,18,110,42],
  wrapColumns: [1,2,5,8,11,12],
  titleText: 'Pedidos e cenários de avaliação',
  subtitle: 'Prévias de até 500 caracteres. Os JSONL do pacote conservam os textos e anexos completos.',
});
for (const column of ['G','J']) {
  requestSheet.getRange(`${column}6:${column}${requestRange.lastRow}`).setNumberFormat('#,##0');
  requestSheet.getRange(`${column}6:${column}${requestRange.lastRow}`).format.horizontalAlignment = 'right';
}
for (const column of ['D','E','H','K']) requestSheet.getRange(`${column}6:${column}${requestRange.lastRow}`).format.horizontalAlignment = 'center';
requestSheet.getRange(`H6:H${requestRange.lastRow}`).conditionalFormats.add('containsText', {text:'SIM',format:{fill:palette.amber,font:{color:palette.amberInk}}});

const expectedRows = expected.map((g) => [g.id_pedido,g.acao_esperada,g.id_pdm_esperado ?? '',
  g.codigos_relevantes.join(', '),JSON.stringify(g.atributos_esperados),g.observacao,
  g.avaliar_recuperacao_pdm ? 'SIM' : 'NÃO',g.desafio_linguagem_livre ? 'SIM' : 'NÃO',g.grupo_identidade ?? '']);
const expectedRange = dataTable(expectedSheet, {
  name:'GabaritoAvaliacao',
  headers:['ID do pedido','Ação esperada','Classe esperada','Códigos relevantes','Atributos esperados (JSON)',
    'Observação do gabarito','Avaliar recuperação PDM','Desafio de linguagem livre','Grupo de identidade'],
  rows:expectedRows,widths:[20,31,14,44,105,105,20,20,34],wrapColumns:[1,3,4,5,8],
  titleText:'Gabarito de avaliação',
  subtitle:'Uso exclusivo na avaliação. Não incluir em índices nem enviar à inferência.',
});
expectedSheet.getRange(`G6:H${expectedRange.lastRow}`).format.horizontalAlignment='center';

// Overview formulas read the three data sheets; labels are preserved business dimensions.
base(overview,'J',51);
[31,15,3,39,15,3,4,12,38,12].forEach((width,index)=>{overview.getRange(`${excelColumn(index)}1:${excelColumn(index)}51`).format.columnWidth=width;});
overview.getRange('A5:J51').format.rowHeightPx=23;
title(overview,'Cadastro sintético de materiais','Base de materiais e cenários para avaliar o fluxo de cadastro.','J');
overview.getRange('A6:B6').values=[['Cobertura','Quantidade']];
header(overview,'A6:B6');
const materialEnd=materialRange.lastRow, requestEnd=requestRange.lastRow, expectedEnd=expectedRange.lastRow;
const metrics=[
  ['Materiais',`=COUNTA('Materiais'!$A$6:$A$${materialEnd})`],
  ['Classes com materiais','=COUNTIFS($J$7:$J$50,">0")'],
  ['Pedidos',`=COUNTA('Pedidos'!$A$6:$A$${requestEnd})`],
  ['Respostas no gabarito',`=COUNTA('Gabarito'!$A$6:$A$${expectedEnd})`],
  ['Textos acima de 500 caracteres',`=COUNTIFS('Pedidos'!$G$6:$G$${requestEnd},">500")`],
  ['Anexos acima de 500 caracteres',`=COUNTIFS('Pedidos'!$J$6:$J$${requestEnd},">500")`],
  ['Maior texto (caracteres)',`=MAX('Pedidos'!$G$6:$G$${requestEnd})`],
];
metrics.forEach(([label,formula],i)=>{overview.getRange(`A${i+7}`).values=[[label]];overview.getRange(`B${i+7}`).formulas=[[formula]];});
overview.getRange('A17:B17').values=[['Status dos materiais','Materiais']];
header(overview,'A17:B17');
['ATIVO','BLOQUEADO','OBSOLETO'].forEach((status,i)=>{
  overview.getRange(`A${18+i}`).values=[[status]];
  overview.getRange(`B${18+i}`).formulas=[[`=COUNTIFS('Materiais'!$M$6:$M$${materialEnd},A${18+i})`]];
});
overview.getRange('A24:B24').values=[['Divisão dos pedidos','Pedidos']];header(overview,'A24:B24');
['dev','test'].forEach((split,i)=>{overview.getRange(`A${25+i}`).values=[[split]];overview.getRange(`B${25+i}`).formulas=[[`=COUNTIFS('Pedidos'!$D$6:$D$${requestEnd},A${25+i})`]];});
overview.getRange('D6:E6').values=[['Família de cenários','Pedidos']];header(overview,'D6:E6');
families.forEach(([family],i)=>{overview.getRange(`D${7+i}`).values=[[family]];overview.getRange(`E${7+i}`).formulas=[[`=COUNTIFS('Pedidos'!$C$6:$C$${requestEnd},D${7+i})`]];});
overview.getRange('D18:E18').values=[['Ação no gabarito','Pedidos']];header(overview,'D18:E18');
const actions=['REUTILIZAR','ESTENDER_CENTRO','PROPOR_CADASTRO','PENDENTE_INFORMACAO','REVISAR_CONFLITO','REVISAR_DUPLICIDADE','REVISAR_BLOQUEIO','REVISAR_OBSOLESCENCIA','INDICAR_SUBSTITUTO','FORA_DA_PDM','REVISAR_CLASSIFICACAO','REVISAR_FISCAL','PEDIDO_INVALIDO'];
actions.forEach((action,i)=>{overview.getRange(`D${19+i}`).values=[[action]];overview.getRange(`E${19+i}`).formulas=[[`=COUNTIFS('Gabarito'!$B$6:$B$${expectedEnd},D${19+i})`]];});
overview.getRange('H6:J6').values=[['Classe PDM','Nome da classe','Materiais']];header(overview,'H6:J6');
catalog.classes.forEach((c,i)=>{
  let label=c.nomes_permitidos[0];
  if(c.id_pdm==='PDM050')label='CONEXÕES (11 NOMES)';
  if(c.id_pdm==='PDM100')label='FILTROS (5 QUALIFICADORES)';
  if(c.id_pdm==='PDM110')label='SOBRESSALENTES (62 NOMES)';
  const row=i+7;
  overview.getRange(`H${row}:I${row}`).values=[[c.id_pdm,label]];
  overview.getRange(`J${row}`).formulas=[[`=COUNTIFS('Materiais'!$B$6:$B$${materialEnd},H${row})`]];
});
overview.getRange('A35').values=[['Fonte e escopo']];
overview.getRange('A35').format.font={name:font,size:11,bold:true,color:palette.navy};
const sourceLines=[
  'Fonte: 03_padrao_cadastro_PDM.xlsx e geração sintética dos dados de avaliação.',
  `PDM versionada pela extração tabular. Versão do snapshot: ${catalog.version}.`,
  'NCM aplicado pelo snapshot da PDM. Vigência oficial não consultada.',
  'CAs fictícios de cinco dígitos. Produtos sintéticos sem consulta externa.',
  'Pedidos exibe prévias de até 500 caracteres; os JSONL preservam o conteúdo integral.',
  'O caso de 50.001 caracteres está integral em requests.jsonl, no pacote do projeto.',
  'Cenário, split, fixture e gabarito servem à avaliação; não entram na inferência.',
  'Família agrupa os cenários para leitura. O identificador original foi preservado.',
];
sourceLines.forEach((line,i)=>{overview.getRange(`A${36+i}`).values=[[line]];});
overview.getRange('A36:F43').format.font={name:font,size:10,color:palette.muted};
overview.getRange('A36:F43').format.wrapText=false;
for(const range of ['B7:B13','B18:B20','B25:B26','E7:E14','E19:E31','J7:J50']){
  overview.getRange(range).setNumberFormat('#,##0');
  overview.getRange(range).format.horizontalAlignment='right';
}
overview.getRange('A7:A13').format.wrapText=true;
overview.getRange('A11:B12').format.rowHeightPx=38;
overview.getRange('I7:I50').format.wrapText=true;
overview.getRange('H6:J6').format.rowHeightPx=36;

workbook.recalculate();

const checks={
  materials:overview.getRange('B7').values[0][0],classes:overview.getRange('B8').values[0][0],
  requests:overview.getRange('B9').values[0][0],expected:overview.getRange('B10').values[0][0],
  longTexts:overview.getRange('B11').values[0][0],maxText:overview.getRange('B13').values[0][0],
};
if(checks.materials!==materials.length || checks.classes!==catalog.classes.length || checks.requests!==requests.length || checks.expected!==expected.length) throw new Error('Contagens calculadas divergentes: '+JSON.stringify(checks));
console.log(JSON.stringify({verification:checks,outputDir}));
console.log((await workbook.inspect({kind:'table',range:'Visao geral!A6:E14',include:'values,formulas',tableMaxRows:9,tableMaxCols:5,maxChars:4500})).ndjson);
console.log((await workbook.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:30},summary:'Erros de fórmulas',maxChars:2000})).ndjson);

await fs.mkdir(outputDir,{recursive:true});
const previews=[
  ['Visao geral','A1:J51','visao_geral.png'],
  ['Materiais','A1:E10','materiais.png'],
  ['Pedidos','A1:H9','pedidos.png'],
  ['Gabarito','A1:E9','gabarito.png'],
];
const longIndex=requests.findIndex((r)=>chars(r.texto).length>500);
if(longIndex>=0)previews.push(['Pedidos',`E${longIndex+6}:M${longIndex+6}`,'pedido_longo.png']);
for(const [sheetName,range,filename] of previews){
  const preview=await workbook.render({sheetName,range,scale:1,format:'png'});
  await fs.writeFile(path.join(outputDir,filename),new Uint8Array(await preview.arrayBuffer()));
}
const xlsx=await SpreadsheetFile.exportXlsx(workbook);
const target=path.join(outputDir,'cadastro_sintetico_pdm.xlsx');
await xlsx.save(target);
console.log(JSON.stringify({saved:target,previews:previews.map((p)=>p[2])}));
