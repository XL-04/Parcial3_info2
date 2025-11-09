# interactivo.py
import os
from clases import GestorDICOM
import cv2
import matplotlib.pyplot as plt

# --- Funciones de utilidad ---
def pedir_ruta_default():
    default = os.path.join('.', 'datos')
    ruta = input(f"Ruta de la carpeta DICOM (Enter para usar '{default}'): ").strip()
    return ruta if ruta else default

def pedir_nombre_archivo(default_name):
    nombre = input(f"Nombre de archivo a guardar (sin carpeta) [{default_name}]: ").strip()
    return nombre if nombre else default_name

def asegurar_carpeta_resultados(study_name):
    base = "resultados"
    carpeta = os.path.join(base, study_name)
    os.makedirs(carpeta, exist_ok=True)
    return carpeta

def mostrar_imagen_cv2(image_bgr, title="Imagen"):
    plt.figure(figsize=(6,6))
    plt.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    plt.axis('off'); plt.title(title)
    plt.show()

def mostrar_gray_comparativa(original, modificado, title="Comparación"):
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.imshow(original, cmap='gray'); plt.title("Original"); plt.axis('off')
    plt.subplot(1,2,2)
    plt.imshow(modificado, cmap='gray'); plt.title(title); plt.axis('off')
    plt.tight_layout(); plt.show()

def guardar_imagen(path, image):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    cv2.imwrite(path, image)

# --- Menú interactivo ---
def main():
    gestor = GestorDICOM()
    print("=== MENÚ  ===")

    while True:
        print("\nOpciones:")
        print("1. Cargar carpeta DICOM")
        print("2. Mostrar cortes 3D (desde volumen reconstruido)")
        print("3. Hacer ZOOM (recorte) y guardar")
        print("4. Segmentar slice y guardar")
        print("5. Transformación morfológica y guardar")
        print("6. Convertir a NIfTI (guardar .nii)")
        print("7. Guardar estudios (.npz + metadata.json + csv resumen)")
        print("8. Listar estudios cargados")
        print("9. Salir")
        op = input("Seleccione una opción: ").strip()

        try:
            if op == "1":
                ruta = pedir_ruta_default()
                nombre = input("Nombre del estudio (opcional): ").strip() or None
                estudio = gestor.crear_estudio_desde_carpeta(ruta, nombre)
                key = nombre or os.path.basename(os.path.normpath(ruta))
                print(f"Estudio cargado: {key}, shape: {estudio.forma}")

            elif op == "2":
                key = input("Nombre del estudio: ").strip()
                estudio = gestor.almacen.get(key)
                if not estudio: print("No se encontró estudio"); continue
                default = f"{key}_cortes.png"
                nombre_arch = pedir_nombre_archivo(default)
                carpeta = asegurar_carpeta_resultados(key)
                outpath = os.path.join(carpeta, nombre_arch)
                estudio.mostrar_cortes(savepath=outpath, show=True)
                print("Guardado en:", outpath)

            elif op == "3":
                key = input("Nombre del estudio: ").strip()
                estudio = gestor.almacen.get(key)
                if not estudio: print("No existe estudio"); continue
                print("Slice index válido: 0 ..", estudio.forma[0]-1)
                si = int(input("slice_index: "))
                x1, y1 = map(int, input("x1 y1 (espacio): ").split())
                x2, y2 = map(int, input("x2 y2 (espacio): ").split())
                recorte = estudio.zoom(si, x1, y1, x2, y2)
                carpeta = asegurar_carpeta_resultados(key)
                default_name = f"{key}_zoom_s{si}.png"
                nombre_arch = pedir_nombre_archivo(default_name)
                path = os.path.join(carpeta, nombre_arch)
                guardar_imagen(path, recorte)
                mostrar_imagen_cv2(recorte, title=f"Zoom {key} s{si}")
                print("Guardado en:", path)

            elif op == "4":
                key = input("Nombre del estudio: ").strip()
                estudio = gestor.almacen.get(key)
                if not estudio: print("No existe estudio"); continue
                print("Slice index válido: 0 ..", estudio.forma[0]-1)
                si = int(input("slice_index: "))
                tipo = input("Tipo (binary, binary_inv, trunc, tozero, tozero_inv, otsu): ").strip()
                umbral = 127
                if tipo != "otsu":
                    umbral = int(input("Umbral (0-255): "))
                mask = estudio.segmentar(si, tipo, umbral)
                carpeta = asegurar_carpeta_resultados(key)
                default_name = f"{key}_seg_s{si}.png"
                nombre_arch = pedir_nombre_archivo(default_name)
                path = os.path.join(carpeta, nombre_arch)
                guardar_imagen(path, mask)
                mostrar_gray_comparativa(estudio._normalize_to_uint8(estudio.imagen_3d[si]),
                                         mask, title=f"Segmentación s{si}")
                print("Guardado en:", path)

            elif op == "5":
                key = input("Nombre del estudio: ").strip()
                estudio = gestor.almacen.get(key)
                if not estudio: print("No existe estudio"); continue
                print("Slice index válido: 0 ..", estudio.forma[0]-1)
                si = int(input("slice_index: "))
                oper = input("Operación (erode, dilate, open, close, gradient, tophat, blackhat): ").strip()
                k = int(input("Tamaño kernel (ej 3): "))
                res = estudio.transformacion_morfologica(si, oper, k)
                carpeta = asegurar_carpeta_resultados(key)
                default_name = f"{key}_morph_s{si}.png"
                nombre_arch = pedir_nombre_archivo(default_name)
                path = os.path.join(carpeta, nombre_arch)
                guardar_imagen(path, res)
                mostrar_gray_comparativa(estudio._normalize_to_uint8(estudio.imagen_3d[si]), res,
                                         title=f"{oper} s{si}")
                print("Guardado en:", path)

            elif op == "6":
                key = input("Nombre del estudio: ").strip()
                estudio = gestor.almacen.get(key)
                if not estudio: print("No existe estudio"); continue
                default_name = f"{key}.nii"
                nombre_arch = pedir_nombre_archivo(default_name)
                carpeta = asegurar_carpeta_resultados(key)
                outpath = os.path.join(carpeta, nombre_arch)
                estudio.convertir_a_nifti(outpath)
                print("NIfTI guardado en:", outpath)

            elif op == "7":
                info = gestor.guardar_estudios_como_npz_json()
                print("Estudios guardados en carpetas:", info["carpetas"])
                print("CSV metadata:", info["csv"])

            elif op == "8":
                if not gestor.almacen:
                    print("No hay estudios cargados.")
                else:
                    print("Estudios cargados:")
                    for k in gestor.almacen.keys():
                        print("-", k)

            elif op == "9":
                print("Saliendo.")
                break
            else:
                print("Opción no válida.")

        except Exception as e:
            print("Ocurrió un error:", str(e))


if __name__ == "__main__":
    main()