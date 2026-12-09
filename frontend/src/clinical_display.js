// Présentation uniquement : ne jamais modifier les codes transmis aux modèles.
const BOOLEAN_FIELDS = new Set([
  'cea_high','ca199_high','obstruction','emvi_any','crm_pre_pos','crt_capecitabine',
  'crt_5fu','t_downstage','n_downstage','mri_stage_regression','post_tumor_disappearance',
  'endoscopic_relief','tx_crt_only','tx_consolidation','tx_induction','tx_other',
  'rectal_lower','rectal_middle','rectal_upper'
]);
const DESCRIPTIONS = {
  sex_male:'Codage de la cohorte : 0 = femme ; 1 = homme.',
  distance_anal_verge_cm:'Distance entre le pôle inférieur de la tumeur et la marge anale ; valeur en centimètres (cm).',
  tumor_size_mm:'Taille tumorale avant traitement, mesurée en millimètres (mm).',
  cea_value:'Antigène carcino-embryonnaire (ACE/CEA) au bilan initial ; ng/mL.',
  cea_post:'Antigène carcino-embryonnaire après traitement ; ng/mL.',
  emvi_any:'Invasion vasculaire extramurale, codée oui ou non.',
  crm_pre_pos:'Marge de résection circonférentielle potentiellement menacée.',
  ecog:'Indice de performance ECOG ; le code est conservé tel quel.',
  recist_score:'Score RECIST codé dans le jeu de données. Aucune équivalence clinique n’est supposée sans dictionnaire source.',
  pdl1_cps:'Score positif combiné PD-L1 (CPS).',
  rt_dose_gy:'Dose de radiothérapie exprimée en gray (Gy).',
  tumor_reduction_pct:'Variation relative de la taille tumorale, en pourcentage.'
};
const LABELS={
  tx_crt_only:'Radiochimiothérapie seule',tx_consolidation:'Consolidation',
  tx_induction:'Induction',tx_other:'Autre protocole',
  rectal_lower:'Rectum inférieur',rectal_middle:'Rectum moyen',rectal_upper:'Rectum supérieur',
  source_detail:'Origine détaillée des données'
};
const LOCATION={lower:'Rectum inférieur',middle:'Rectum moyen',upper:'Rectum supérieur'};
const TREATMENT={CRT:'Radiochimiothérapie',CONSOLIDATION:'Chimiothérapie de consolidation',INDUCTION:'Chimiothérapie d’induction',OTHER:'Autre traitement'};
const norm=v=>Number(v);
const coded=(v, mapping)=>((v === 0 || v === 1 || v === '0' || v === '1')?mapping[norm(v)]:null);
export const readableLabel = key => LABELS[key]||key;
export function descriptionFor(key,field){return DESCRIPTIONS[key]||((field?.format&&field.format.includes('0 ='))?field.format:null);}
export function formatNumber(value){const n=Number(value);return Number.isFinite(n)?new Intl.NumberFormat('fr-FR',{maximumFractionDigits:5}).format(n):String(value);}
export function displayValue(key,value,field){
  if(value===null||value===undefined||value==='')return '—';
  if(key==='sex_male')return coded(value,{0:'Femme',1:'Homme'})??String(value);
  if(BOOLEAN_FIELDS.has(key))return coded(value,{0:'Non',1:'Oui'})??String(value);
  if(key==='treatment')return TREATMENT[value]||String(value);
  if(key==='rectal_location')return LOCATION[value]||String(value);
  if(typeof value==='number'||typeof value==='string'&&value.trim()!==''&&Number.isFinite(Number(value))){
    const rendered=formatNumber(value);
    return field?.unit ? `${rendered} ${field.unit}` : rendered;
  }
  return String(value);
}
export function editableOptions(field){
  return (field.values||[]).map(v=>({value:v,label:displayValue(field.key,v,field)}));
}
