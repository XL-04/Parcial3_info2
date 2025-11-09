import os
import json
import numpy as np
import pandas as pd
import pydicom
import nibabel as nib
import cv2
import matplotlib.pyplot as plt
from datetime import datetime

# --- convertir MultiValue u objetos DICOM no serializables a algo JSON/CSV ---
def convertir_multivalue(obj):
    if isinstance(obj, dict):
        return {k: convertir_multivalue(v) for k,v in obj.items()}
    elif isinstance(obj, list):
        return [convertir_multivalue(i) for i in obj]
    elif 'MultiValue' in str(type(obj)):
        return list(obj)
    else:
        return obj

# ========================= Clase EstudioImaginologico =========================
class EstudioImaginologico:
    def __init__(self, study_date, study_time, modality, description,
                 series_time, imagen_3d, pixel_spacing=None,
                 slice_thickness=None, dicom_metadata=None):
        self.study_date = study_date
        self.study_time = study_time
        self.study_modality = modality
        self.study_description = description
        self.series_time = series_time
        self.duracion_estudio = self._calcular_duracion(study_time, series_time)
        self.imagen_3d = imagen_3d.astype(np.float32)
        self.forma = self.imagen_3d.shape  # (slices, rows, cols)
        self.pixel_spacing = pixel_spacing
        self.slice_thickness = slice_thickness
        self.dicom_metadata = dicom_metadata or {}

    def _calcular_duracion(self, t1, t2):
        try:
            if not t1 or not t2:
                return None
            def conv(hhmmss):
                hhmmss = str(hhmmss).replace(":", "")
                hhmmss = (hhmmss + "000000")[:6]
                return datetime.strptime(hhmmss, "%H%M%S")
            return abs((conv(t2) - conv(t1)).total_seconds())
        except Exception:
            return None

    def _normalize_to_uint8(self, img):
        imgf = img.astype(np.float32)
        mn = float(np.min(imgf))
        mx = float(np.max(imgf))
        if mx == mn:
            return np.zeros_like(imgf, dtype=np.uint8)
        out = (imgf - mn) / (mx - mn) * 255.0
        return out.astype(np.uint8)

    # --- Mostrar cortes 3D ---
    def mostrar_cortes(self, savepath=None, show=True):
        vol = self.imagen_3d
        s, h, w = vol.shape
        axial = vol[s // 2, :, :]
        coronal = vol[:, h // 2, :]
        sagital = vol[:, :, w // 2]

        fig, axs = plt.subplots(1, 3, figsize=(15, 5))
        axs[0].imshow(np.rot90(coronal), cmap='gray'); axs[0].set_title('Coronal')
        axs[1].imshow(np.rot90(sagital), cmap='gray'); axs[1].set_title('Sagital')
        axs[2].imshow(np.rot90(axial), cmap='gray'); axs[2].set_title('Axial')
        for ax in axs: ax.axis('off')
        plt.tight_layout()
        if savepath:
            os.makedirs(os.path.dirname(savepath) or ".", exist_ok=True)
            plt.savefig(savepath, dpi=200)
        if show:
            plt.show()
        plt.close(fig)

    # --- Zoom / recorte ---
    def zoom(self, slice_index, x1, y1, x2, y2, resize_to=None, show=True):
        s, h, w = self.imagen_3d.shape
        if slice_index < 0 or slice_index >= s:
            raise ValueError("slice_index fuera de rango")
        slice_img = self.imagen_3d[slice_index]
        x1c, x2c = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
        y1c, y2c = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
        if x2c <= x1c or y2c <= y1c:
            raise ValueError("Coordenadas inválidas")

        rec = slice_img[y1c:y2c, x1c:x2c]
        rec8 = self._normalize_to_uint8(rec)
        rec_bgr = cv2.cvtColor(rec8, cv2.COLOR_GRAY2BGR)

        if self.pixel_spacing and len(self.pixel_spacing) >= 2:
            row_sp, col_sp = float(self.pixel_spacing[0]), float(self.pixel_spacing[1])
        else:
            row_sp, col_sp = 1.0, 1.0
        ancho_mm = (x2c - x1c) * col_sp
        alto_mm = (y2c - y1c) * row_sp

        cv2.rectangle(rec_bgr, (0, 0), (rec_bgr.shape[1]-1, rec_bgr.shape[0]-1), (0, 255, 0), 2)
        texto = f"{ancho_mm:.2f}mm x {alto_mm:.2f}mm"
        cv2.putText(rec_bgr, texto, (5,25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)

        if resize_to:
            rec_bgr = cv2.resize(rec_bgr, resize_to)
        return rec_bgr

    # --- Segmentación ---
    def segmentar(self, slice_index, tipo='otsu', umbral=127):
        s, h, w = self.imagen_3d.shape
        if slice_index < 0 or slice_index >= s:
            raise ValueError("slice_index fuera de rango")
        img8 = self._normalize_to_uint8(self.imagen_3d[slice_index])
        if tipo == 'otsu':
            _, mask = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
        else:
            flags = {
                'binary': cv2.THRESH_BINARY,
                'binary_inv': cv2.THRESH_BINARY_INV,
                'trunc': cv2.THRESH_TRUNC,
                'tozero': cv2.THRESH_TOZERO,
                'tozero_inv': cv2.THRESH_TOZERO_INV
            }
            flag = flags.get(tipo, cv2.THRESH_BINARY)
            _, mask = cv2.threshold(img8, umbral, 255, flag)
        return mask

    # --- Transformación morfológica ---
    def transformacion_morfologica(self, slice_index, operacion='open', kernel_size=3):
        img8 = self._normalize_to_uint8(self.imagen_3d[slice_index])
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size))
        if operacion == 'erode':
            res = cv2.erode(img8, kernel)
        elif operacion == 'dilate':
            res = cv2.dilate(img8, kernel)
        else:
            ops = {
                'open': cv2.MORPH_OPEN,
                'close': cv2.MORPH_CLOSE,
                'gradient': cv2.MORPH_GRADIENT,
                'tophat': cv2.MORPH_TOPHAT,
                'blackhat': cv2.MORPH_BLACKHAT
            }
            op = ops.get(operacion, cv2.MORPH_OPEN)
            res = cv2.morphologyEx(img8, op, kernel)
        return res

    # --- Guardar como NIfTI ---
    def convertir_a_nifti(self, output_path):
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        arr = self.imagen_3d.astype(np.float32)
        nif = nib.Nifti1Image(arr, affine=np.eye(4))
        nib.save(nif, output_path)
        return output_path

    # --- Guardar en carpeta con JSON ---
    def guardar_en_carpeta(self, carpeta_base='resultados'):
        uid = None
        if isinstance(self.dicom_metadata, dict):
            uid = self.dicom_metadata.get('StudyInstanceUID')
        if not uid:
            uid = f"estudio_{int(datetime.now().timestamp())}"
        carpeta = os.path.join(carpeta_base, str(uid))
        os.makedirs(carpeta, exist_ok=True)

        # Guardar imagen 3D
        np.savez_compressed(os.path.join(carpeta, 'imagen_3d.npz'), imagen=self.imagen_3d)

        # Guardar metadata JSON
        meta = {
            "study_date": self.study_date,
            "study_time": self.study_time,
            "modality": self.study_modality,
            "description": self.study_description,
            "series_time": self.series_time,
            "duracion_segundos": self.duracion_estudio,
            "shape": self.forma,
            "pixel_spacing": self.pixel_spacing,
            "slice_thickness": self.slice_thickness
        }
        meta = convertir_multivalue(meta)
        with open(os.path.join(carpeta, 'metadata.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        return carpeta

# ========================= Clase GestorDICOM =========================
class GestorDICOM:
    def __init__(self):
        self.almacen = {}  # key -> EstudioImaginologico

    # --- Listar archivos DICOM ---
    def _listar_archivos_recursivo(self, carpeta):
        if os.path.isfile(carpeta): return [carpeta]
        rutas = []
        for root, dirs, files in os.walk(carpeta):
            for f in files: rutas.append(os.path.join(root,f))
        return sorted(rutas)

    # --- Leer datasets ---
    def _leer_datasets(self, carpeta):
        rutas = self._listar_archivos_recursivo(carpeta)
        datasets = []
        for r in rutas:
            try:
                ds = pydicom.dcmread(r, force=True)
                if hasattr(ds, 'PixelData') or (hasattr(ds,'Rows') and hasattr(ds,'Columns')):
                    datasets.append(ds)
            except: continue
        fallback=[0]
        def keyfn(item):
            try: return int(getattr(item,'InstanceNumber'))
            except:
                try:
                    ipp = getattr(item,'ImagePositionPatient',None)
                    if ipp and len(ipp)>=3: return float(ipp[2])
                except: pass
                fallback[0]+=1
                return fallback[0]
        return sorted(datasets, key=keyfn)

    # --- Reconstruir volumen 3D ---
    def reconstruir_volumen(self, datasets):
        if not datasets: raise ValueError("No hay datasets con imagen.")
        slices=[]
        for ds in datasets:
            try:
                arr = ds.pixel_array.astype(np.float32)
                slope = float(getattr(ds,'RescaleSlope',1.0))
                intercept = float(getattr(ds,'RescaleIntercept',0.0))
                arr = arr*slope + intercept
                slices.append(arr)
            except: continue
        if len(slices)==0: raise ValueError("No fue posible extraer pixel_array")
        max_r = max([s.shape[0] for s in slices])
        max_c = max([s.shape[1] for s in slices])
        padded=[]
        for s in slices:
            r,c = s.shape
            pad_r, pad_c = max_r-r, max_c-c
            if pad_r==0 and pad_c==0: padded.append(s)
            else: padded.append(np.pad(s, ((0,pad_r),(0,pad_c)), mode='constant', constant_values=0))
        volume = np.stack(padded, axis=0).astype(np.float32)
        ps, st = None, None
        for ds in datasets:
            try: ps = tuple(map(float, ds.PixelSpacing)); break
            except: ps=None
        for ds in datasets:
            try: st = float(ds.SliceThickness); break
            except: st=None
        return volume, ps, st

    # --- Crear estudio desde carpeta ---
    def crear_estudio_desde_carpeta(self, carpeta, nombre_obj=None):
        datasets = self._leer_datasets(carpeta)
        if not datasets: raise ValueError("No se encontraron archivos DICOM con imagen")
        vol, ps, st = self.reconstruir_volumen(datasets)
        first = datasets[0]
        meta={}
        for tag in ['StudyDate','StudyTime','Modality','StudyDescription','SeriesTime','PatientName','StudyInstanceUID']:
            meta[tag] = getattr(first, tag, None)
        estudio = EstudioImaginologico(
            study_date = str(meta.get('StudyDate')) if meta.get('StudyDate') else None,
            study_time = str(meta.get('StudyTime')) if meta.get('StudyTime') else None,
            modality = str(meta.get('Modality')) if meta.get('Modality') else None,
            description = str(meta.get('StudyDescription')) if meta.get('StudyDescription') else None,
            series_time = str(meta.get('SeriesTime')) if meta.get('SeriesTime') else None,
            imagen_3d = vol,
            pixel_spacing = ps,
            slice_thickness = st,
            dicom_metadata = meta
        )
        key = nombre_obj or os.path.basename(os.path.normpath(carpeta))
        self.almacen[key] = estudio
        return estudio

    # --- Exportar CSV ---
    def exportar_metadata_a_csv(self, carpeta_salida='resultados', nombre_csv='metadata_estudios.csv'):
        filas=[]
        for nombre, est in self.almacen.items():
            fila = {
                "nombre": nombre,
                "study_date": est.study_date,
                "study_time": est.study_time,
                "modality": est.study_modality,
                "description": est.study_description,
                "series_time": est.series_time,
                "duracion_segundos": est.duracion_estudio,
                "shape": est.forma,
                "pixel_spacing": est.pixel_spacing,
                "slice_thickness": est.slice_thickness
            }
            fila = convertir_multivalue(fila)
            filas.append(fila)
        df = pd.DataFrame(filas)
        os.makedirs(carpeta_salida, exist_ok=True)
        ruta = os.path.join(carpeta_salida, nombre_csv)
        df.to_csv(ruta, index=False)
        return ruta

    # --- Guardar todos los estudios ---
    def guardar_estudios_como_npz_json(self, carpeta_resultados='resultados'):
        os.makedirs(carpeta_resultados, exist_ok=True)
        rutas = {}
        for nombre, estudio in self.almacen.items():
            carpeta = estudio.guardar_en_carpeta(carpeta_base=carpeta_resultados)
            rutas[nombre] = carpeta
        csv_path = self.exportar_metadata_a_csv(carpeta_salida=carpeta_resultados)
        return {"carpetas": rutas, "csv": csv_path}