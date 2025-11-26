import argparse
import sys
import os
import cv2
import numpy as np

def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    return img

def show(title: str, img: np.ndarray) -> None:
    cv2.imshow(title, img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

def blur_gaussian(img: np.ndarray, k: int = 5) -> np.ndarray:
    k = max(1, k)
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(img, (k, k), 0)

def canny_edges(img: np.ndarray, t1: int = 100, t2: int = 200) -> np.ndarray:
    if img.ndim == 3:
        img = to_gray(img)
    return cv2.Canny(img, t1, t2)

def threshold_binary(img: np.ndarray, thresh: int = 127) -> np.ndarray:
    if img.ndim == 3:
        gray = to_gray(img)
    else:
        gray = img
    _, th = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY)
    return th

def resize(img: np.ndarray, scale: float = 0.5) -> np.ndarray:
    h, w = img.shape[:2]
    nh, nw = int(h * scale), int(w * scale)
    nh = max(1, nh)
    nw = max(1, nw)
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

def draw_shapes(img: np.ndarray) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    cv2.rectangle(out, (10, 10), (w // 3, h // 3), (0, 255, 0), 2)
    cv2.circle(out, (w // 2, h // 2), min(w, h) // 6, (255, 0, 0), 2)
    cv2.putText(out, "OpenCV", (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return out

def save_image(path: str, img: np.ndarray) -> None:
    ok = cv2.imwrite(path, img)
    if not ok:
        raise RuntimeError("No se pudo guardar la imagen")

def video_capture():
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise RuntimeError("No se pudo abrir la cámara")
    mode = "normal"
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if mode == "gray":
            vis = to_gray(frame)
        elif mode == "blur":
            vis = blur_gaussian(frame, 7)
        elif mode == "edges":
            vis = canny_edges(frame, 80, 160)
        else:
            vis = frame
        cv2.imshow("Camara", vis)
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'):
            break
        elif k == ord('g'):
            mode = "gray"
        elif k == ord('b'):
            mode = "blur"
        elif k == ord('e'):
            mode = "edges"
        elif k == ord('n'):
            mode = "normal"
    cap.release()
    cv2.destroyAllWindows()

def interactive_menu():
    print("Funciones basicas de OpenCV")
    print("1: Abrir y mostrar imagen")
    print("2: Gris")
    print("3: Desenfoque")
    print("4: Bordes (Canny)")
    print("5: Umbral binario")
    print("6: Redimensionar")
    print("7: Dibujar formas")
    print("8: Guardar resultado")
    print("9: Camara en vivo (g/b/e/n)")
    print("0: Salir")
    img = None
    res = None
    while True:
        op = input("Selecciona opcion: ").strip()
        if op == "1":
            p = input("Ruta de imagen: ").strip().strip('"')
            try:
                img = load_image(p)
                res = img
                show("Imagen", img)
            except Exception as e:
                print(f"Error: {e}")
        elif op == "2":
            if res is None:
                print("Carga una imagen primero")
            else:
                res = to_gray(res)
                show("Gris", res)
        elif op == "3":
            if res is None:
                print("Carga una imagen primero")
            else:
                k = input("Kernel impar (ej 5): ").strip()
                k = int(k) if k.isdigit() else 5
                res = blur_gaussian(res, k)
                show("Blur", res)
        elif op == "4":
            if res is None:
                print("Carga una imagen primero")
            else:
                t1 = input("Umbral 1 (ej 100): ").strip()
                t2 = input("Umbral 2 (ej 200): ").strip()
                t1 = int(t1) if t1.isdigit() else 100
                t2 = int(t2) if t2.isdigit() else 200
                res = canny_edges(res, t1, t2)
                show("Canny", res)
        elif op == "5":
            if res is None:
                print("Carga una imagen primero")
            else:
                t = input("Umbral (0-255, ej 127): ").strip()
                t = int(t) if t.isdigit() else 127
                res = threshold_binary(res, t)
                show("Umbral", res)
        elif op == "6":
            if res is None:
                print("Carga una imagen primero")
            else:
                s = input("Escala (ej 0.5): ").strip()
                try:
                    scale = float(s)
                except Exception:
                    scale = 0.5
                res = resize(res, scale)
                show("Resize", res)
        elif op == "7":
            if res is None:
                print("Carga una imagen primero")
            else:
                res = draw_shapes(res)
                show("Formas", res)
        elif op == "8":
            if res is None:
                print("Nada que guardar")
            else:
                p = input("Ruta destino (ej salida.jpg): ").strip()
                try:
                    save_image(p, res)
                    print("Guardado")
                except Exception as e:
                    print(f"Error: {e}")
        elif op == "9":
            try:
                video_capture()
            except Exception as e:
                print(f"Error: {e}")
        elif op == "0":
            break
        else:
            print("Opcion invalida")

def self_test() -> int:
    img = np.zeros((120, 180, 3), dtype=np.uint8)
    img[30:90, 40:140] = (0, 128, 255)
    g = to_gray(img)
    b = blur_gaussian(img, 5)
    e = canny_edges(img, 50, 150)
    th = threshold_binary(img, 100)
    rz = resize(img, 0.75)
    dr = draw_shapes(img)
    checks = [
        img is not None,
        g.ndim == 2,
        b.shape == img.shape,
        e.ndim == 2,
        th.ndim == 2,
        rz.shape[0] > 0 and rz.shape[1] > 0,
        dr.shape == img.shape,
    ]
    ok = all(checks)
    print("SELF-TEST:", "OK" if ok else "FAIL")
    return 0 if ok else 1

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str)
    parser.add_argument("--operation", type=str, choices=[
        "show", "gray", "blur", "edges", "threshold", "resize", "draw"
    ])
    parser.add_argument("--save", type=str)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--t1", type=int, default=100)
    parser.add_argument("--t2", type=int, default=200)
    parser.add_argument("--thresh", type=int, default=127)
    args = parser.parse_args()
    if args.self_test:
        sys.exit(self_test())
    if args.image and args.operation:
        img = load_image(args.image)
        out = None
        if args.operation == "show":
            show("Imagen", img)
            out = img
        elif args.operation == "gray":
            out = to_gray(img)
        elif args.operation == "blur":
            out = blur_gaussian(img, args.k)
        elif args.operation == "edges":
            out = canny_edges(img, args.t1, args.t2)
        elif args.operation == "threshold":
            out = threshold_binary(img, args.thresh)
        elif args.operation == "resize":
            out = resize(img, args.scale)
        elif args.operation == "draw":
            out = draw_shapes(img)
        if out is not None:
            if args.save:
                save_image(args.save, out)
            else:
                title = f"{args.operation}"
                show(title, out)
        return
    interactive_menu()

if __name__ == "__main__":
    main()

