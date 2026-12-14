export type ModelFamilyId = 'zenith_v5_297k' | 'zenith_v55_1m2_dr' | 'convnext_mf_251k';

export interface ModelFamilyInfo {
  id: ModelFamilyId;
  name: string;
  shortName: string;
  paramsLabel: string;
  compressionLabel: string;
  otaSizeLabel: string;
  onnxPrefix: string;
  meanTestAuc: string;
  description: string;
}

export interface ModalityInfo {
  id: string;
  name: string;
  imagingType: string;
  organSystem: string;
  isMultilabel: boolean;
  bundledOffline: boolean;
  sotaBeat: boolean;
  paperAucV5: string;
  paperAucV55: string;
  medvitSota: string;
  clinicalSummary: string;
  classes: string[];
  classesEs: string[];
}

export const HF_BASE_URL =
  'https://huggingface.co/luisagreda-aidev/zenith-medfound/resolve/main/onnx';

export const MODEL_FAMILIES: Record<ModelFamilyId, ModelFamilyInfo> = {
  zenith_v5_297k: {
    id: 'zenith_v5_297k',
    name: 'Zenith-MedFound v5 (297K)',
    shortName: 'Zenith v5 · 297K',
    paramsLabel: '297K params',
    compressionLabel: '548× smaller',
    otaSizeLabel: '470 KB INT8 OTA',
    onnxPrefix: 'zenith_v5',
    meanTestAuc: '0.9355 / 0.9394 ens',
    description:
      'Ultra-compact looped algebraic cells (D4 + Clifford Cl(2,0) + Zero-Unfold Tropical + Kuramoto S1). Bundled offline for instant zero-network mobile inference.',
  },
  zenith_v55_1m2_dr: {
    id: 'zenith_v55_1m2_dr',
    name: 'Zenith-MedFound v5.5 (1.23M + DR)',
    shortName: 'Zenith v5.5 · 1.23M',
    paramsLabel: '1.23M params',
    compressionLabel: '132× smaller',
    otaSizeLabel: '1.25 MB INT8 OTA',
    onnxPrefix: 'zenith_v55',
    meanTestAuc: '0.9454 / 0.9462 ens',
    description:
      'Precision-scaled backbone with bounded stain/gamma domain randomization (2.93× lower hospital OOD drop; beats MedViTV2-L 162.9M on Retina, Derma & Blood).',
  },
  convnext_mf_251k: {
    id: 'convnext_mf_251k',
    name: 'ConvNeXt-MedFound (251K Ablation)',
    shortName: 'ConvNeXt-MF · 251K',
    paramsLabel: '251K params',
    compressionLabel: '648× smaller',
    otaSizeLabel: '244 KB INT8 OTA',
    onnxPrefix: 'convnext_mf',
    meanTestAuc: '0.9392 / 0.9400 ens',
    description:
      'Ultra-fast pure ConvNeXt control trained under the identical MedFound 4-resolution multigrid protocol (~1.0 MB FP32, ideal for older low-RAM phones).',
  },
};

export const MODALITIES: ModalityInfo[] = [
  {
    id: 'bloodmnist',
    name: 'BloodMNIST',
    imagingType: 'Blood Cell Microscopy',
    organSystem: 'Hematología · Frotis periférico',
    isMultilabel: false,
    bundledOffline: true,
    sotaBeat: true,
    paperAucV5: '0.9994',
    paperAucV55: '0.9993',
    medvitSota: '0.999',
    clinicalSummary:
      'Clasificación de 8 tipos de células sanguíneas normales en microscopía óptica de frotis periférico.',
    classes: [
      'Basophil',
      'Eosinophil',
      'Erythroblast',
      'Immature granulocytes',
      'Lymphocyte',
      'Monocyte',
      'Neutrophil',
      'Platelet',
    ],
    classesEs: [
      'Basófilo',
      'Eosinófilo',
      'Eritroblasto',
      'Granulocitos inmaduros',
      'Linfocito',
      'Monocito',
      'Neutrófilo',
      'Plaqueta',
    ],
  },
  {
    id: 'dermamnist',
    name: 'DermaMNIST',
    imagingType: 'Dermatoscopy',
    organSystem: 'Dermatología · Lesiones cutáneas',
    isMultilabel: false,
    bundledOffline: true,
    sotaBeat: true,
    paperAucV5: '0.9434',
    paperAucV55: '0.9552',
    medvitSota: '0.950',
    clinicalSummary:
      'Triaje dermatoscópico de 7 lesiones pigmentadas (incluyendo melanoma y carcinoma basocelular).',
    classes: [
      'Actinic keratoses',
      'Basal cell carcinoma',
      'Benign keratosis-like',
      'Dermatofibroma',
      'Melanoma',
      'Melanocytic nevi',
      'Vascular lesions',
    ],
    classesEs: [
      'Queratosis actínica',
      'Carcinoma basocelular',
      'Queratosis benigna',
      'Dermatofibroma',
      'Melanoma',
      'Nevus melanocítico',
      'Lesiones vasculares',
    ],
  },
  {
    id: 'retinamnist',
    name: 'RetinaMNIST',
    imagingType: 'Fundus Camera',
    organSystem: 'Oftalmología · Fondo de ojo',
    isMultilabel: false,
    bundledOffline: true,
    sotaBeat: true,
    paperAucV5: '0.7743',
    paperAucV55: '0.8032',
    medvitSota: '0.785',
    clinicalSummary:
      'Graduación ordinal en 5 niveles de severidad de retinopatía diabética en imágenes de fondo de ojo.',
    classes: [
      'Grade 0 · No DR',
      'Grade 1 · Mild NPDR',
      'Grade 2 · Moderate NPDR',
      'Grade 3 · Severe NPDR',
      'Grade 4 · Proliferative DR',
    ],
    classesEs: [
      'Grado 0 · Sin retinopatía',
      'Grado 1 · Leve',
      'Grado 2 · Moderada',
      'Grado 3 · Severa',
      'Grado 4 · Proliferativa',
    ],
  },
  {
    id: 'pneumoniamnist',
    name: 'PneumoniaMNIST',
    imagingType: 'Pediatric Chest X-Ray',
    organSystem: 'Neumología · Radiografía torácica',
    isMultilabel: false,
    bundledOffline: true,
    sotaBeat: false,
    paperAucV5: '0.9821',
    paperAucV55: '0.9897',
    medvitSota: '0.997',
    clinicalSummary:
      'Detección de infiltrados pulmonares compatibles con neumonía en radiografía de tórax pediátrica.',
    classes: ['Normal', 'Pneumonia'],
    classesEs: ['Normal (Sin hallazgos)', 'Neumonía'],
  },
  {
    id: 'breastmnist',
    name: 'BreastMNIST',
    imagingType: 'Breast Ultrasound',
    organSystem: 'Mastología · Ecografía mamaria',
    isMultilabel: false,
    bundledOffline: true,
    sotaBeat: false,
    paperAucV5: '0.8661',
    paperAucV55: '0.9001',
    medvitSota: '0.953',
    clinicalSummary:
      'Diferenciación ecográfica entre lesión mamaria maligna frente a tejido normal o benigno.',
    classes: ['Malignant', 'Normal / Benign'],
    classesEs: ['Maligno (Sospechoso)', 'Normal / Benigno'],
  },
  {
    id: 'organamnist',
    name: 'OrganAMNIST',
    imagingType: 'Abdominal CT (Axial)',
    organSystem: 'Radiología · Tomografía axial',
    isMultilabel: false,
    bundledOffline: true,
    sotaBeat: false,
    paperAucV5: '0.9969',
    paperAucV55: '0.9977',
    medvitSota: '0.999',
    clinicalSummary:
      'Reconocimiento anatómico de 11 órganos abdominales en cortes axiales de tomografía computarizada.',
    classes: [
      'Bladder',
      'Femur-left',
      'Femur-right',
      'Heart',
      'Kidney-left',
      'Kidney-right',
      'Liver',
      'Lung-left',
      'Lung-right',
      'Pancreas',
      'Spleen',
    ],
    classesEs: [
      'Vejiga',
      'Fémur izquierdo',
      'Fémur derecho',
      'Corazón',
      'Riñón izquierdo',
      'Riñón derecho',
      'Hígado',
      'Pulmón izquierdo',
      'Pulmón derecho',
      'Páncreas',
      'Bazo',
    ],
  },
  {
    id: 'pathmnist',
    name: 'PathMNIST',
    imagingType: 'Colon Histopathology',
    organSystem: 'Patología · Biopsia colorrectal',
    isMultilabel: false,
    bundledOffline: false,
    sotaBeat: false,
    paperAucV5: '0.9937',
    paperAucV55: '0.9960',
    medvitSota: '0.999',
    clinicalSummary:
      'Clasificación histopatológica de 9 tipos de tejido en biopsias de cáncer colorrectal (descarga HF bajo demanda).',
    classes: [
      'Adipose',
      'Background',
      'Debris',
      'Lymphocytes',
      'Mucus',
      'Smooth muscle',
      'Normal mucosa',
      'Cancer stroma',
      'Colorectal adenocarcinoma',
    ],
    classesEs: [
      'Tejido adiposo',
      'Fondo',
      'Detritos',
      'Linfocitos',
      'Moco',
      'Músculo liso',
      'Mucosa normal',
      'Estroma tumoral',
      'Adenocarcinoma colorrectal',
    ],
  },
  {
    id: 'octmnist',
    name: 'OCTMNIST',
    imagingType: 'Retinal OCT',
    organSystem: 'Oftalmología · Tomografía óptica',
    isMultilabel: false,
    bundledOffline: false,
    sotaBeat: false,
    paperAucV5: '0.9869',
    paperAucV55: '0.9889',
    medvitSota: '0.996',
    clinicalSummary:
      'Detección de patologías maculares (CNV, DME, Drusen vs Normal) en cortes OCT de retina.',
    classes: ['CNV', 'DME', 'Drusen', 'Normal'],
    classesEs: ['Neovascularización (CNV)', 'Edema macular (DME)', 'Drusas', 'Normal'],
  },
  {
    id: 'chestmnist',
    name: 'ChestMNIST',
    imagingType: 'Chest X-Ray (14-Label)',
    organSystem: 'Radiología · Tórax multietiqueta',
    isMultilabel: true,
    bundledOffline: false,
    sotaBeat: false,
    paperAucV5: '0.7809',
    paperAucV55: '0.8061',
    medvitSota: '0.823',
    clinicalSummary:
      'Evaluación multietiqueta simultánea de 14 hallazgos torácicos (NIH ChestX-ray14).',
    classes: [
      'Atelectasis',
      'Cardiomegaly',
      'Effusion',
      'Infiltration',
      'Mass',
      'Nodule',
      'Pneumonia',
      'Pneumothorax',
      'Consolidation',
      'Edema',
      'Emphysema',
      'Fibrosis',
      'Pleural Thickening',
      'Hernia',
    ],
    classesEs: [
      'Atelectasia',
      'Cardiomegalia',
      'Derrame pleural',
      'Infiltración',
      'Masa',
      'Nódulo',
      'Neumonía',
      'Neumotórax',
      'Consolidación',
      'Edema',
      'Enfisema',
      'Fibrosis',
      'Engrosamiento pleural',
      'Hernia',
    ],
  },
  {
    id: 'organcmnist',
    name: 'OrganCMNIST',
    imagingType: 'Abdominal CT (Coronal)',
    organSystem: 'Radiología · Tomografía coronal',
    isMultilabel: false,
    bundledOffline: false,
    sotaBeat: false,
    paperAucV5: '0.9955',
    paperAucV55: '0.9956',
    medvitSota: '0.999',
    clinicalSummary: 'Reconocimiento de 11 órganos en vistas coronales de TC abdominal.',
    classes: [
      'Bladder',
      'Femur-left',
      'Femur-right',
      'Heart',
      'Kidney-left',
      'Kidney-right',
      'Liver',
      'Lung-left',
      'Lung-right',
      'Pancreas',
      'Spleen',
    ],
    classesEs: [
      'Vejiga',
      'Fémur izquierdo',
      'Fémur derecho',
      'Corazón',
      'Riñón izquierdo',
      'Riñón derecho',
      'Hígado',
      'Pulmón izquierdo',
      'Pulmón derecho',
      'Páncreas',
      'Bazo',
    ],
  },
  {
    id: 'organsmnist',
    name: 'OrganSMNIST',
    imagingType: 'Abdominal CT (Sagittal)',
    organSystem: 'Radiología · Tomografía sagital',
    isMultilabel: false,
    bundledOffline: false,
    sotaBeat: false,
    paperAucV5: '0.9779',
    paperAucV55: '0.9783',
    medvitSota: '0.987',
    clinicalSummary: 'Reconocimiento de 11 órganos en vistas sagitales de TC abdominal.',
    classes: [
      'Bladder',
      'Femur-left',
      'Femur-right',
      'Heart',
      'Kidney-left',
      'Kidney-right',
      'Liver',
      'Lung-left',
      'Lung-right',
      'Pancreas',
      'Spleen',
    ],
    classesEs: [
      'Vejiga',
      'Fémur izquierdo',
      'Fémur derecho',
      'Corazón',
      'Riñón izquierdo',
      'Riñón derecho',
      'Hígado',
      'Pulmón izquierdo',
      'Pulmón derecho',
      'Páncreas',
      'Bazo',
    ],
  },
  {
    id: 'tissuemnist',
    name: 'TissueMNIST',
    imagingType: 'Kidney Cortex Microscopy',
    organSystem: 'Nefropatología · Corteza renal',
    isMultilabel: false,
    bundledOffline: false,
    sotaBeat: false,
    paperAucV5: '0.9284',
    paperAucV55: '0.9345',
    medvitSota: '0.943',
    clinicalSummary:
      'Clasificación de 8 tipos de células de la corteza renal humana en microscopía de fluorescencia.',
    classes: [
      'Collecting Duct',
      'Distal Convoluted Tubule',
      'Glomerular endothelial',
      'Interstitial endothelial',
      'Leukocytes',
      'Podocytes',
      'Proximal Tubule Segments',
      'Thick Ascending Limb',
    ],
    classesEs: [
      'Conducto colector',
      'Túbulo contorneado distal',
      'Endotelio glomerular',
      'Endotelio intersticial',
      'Leucocitos',
      'Podocitos',
      'Túbulo proximal',
      'Rama ascendente gruesa',
    ],
  },
];

export function getModality(id: string): ModalityInfo {
  return MODALITIES.find((m) => m.id === id) ?? MODALITIES[0];
}

export function resolveModelUrls(
  family: ModelFamilyId,
  modalityId: string,
  baseUrl: string
): { localUrl: string | null; remoteUrl: string; filename: string } {
  const info = MODEL_FAMILIES[family];
  const mod = getModality(modalityId);
  const filename = `${info.onnxPrefix}_${modalityId}_224_fp32.onnx`;
  const localUrl =
    family === 'zenith_v5_297k' && mod.bundledOffline
      ? new URL(`models/zenith_v5_297k/${filename}`, baseUrl).href
      : null;
  const remoteUrl = `${HF_BASE_URL}/${family}/${filename}`;
  return { localUrl, remoteUrl, filename };
}
