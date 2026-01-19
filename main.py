import cv2
import numpy as np
import matplotlib.pyplot as plt
import math
import os


class ImageProcessor:
    def __init__(self):
        self.image = None
        self.original_image = None
        self.gray_image = None

    def load_image(self, image_path=None):
        """Wczytuje obraz z pliku JPG"""
        if image_path is None:
            image_path = input("Podaj ścieżkę do obrazu JPG: ")

        if not os.path.exists(image_path):
            print(f"Błąd: Plik {image_path} nie istnieje!")
            return False

        if not image_path.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.tiff')):
            print("Uwaga: Zalecane są pliki JPG, ale obsługiwane są też inne formaty.")

        self.image = cv2.imread(image_path)
        if self.image is None:
            print("Błąd: Nie udało się wczytać obrazu!")
            return False

        self.image = cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
        self.original_image = self.image.copy()

        if len(self.image.shape) == 3:
            self.gray_image = cv2.cvtColor(self.image, cv2.COLOR_RGB2GRAY)
        else:
            self.gray_image = self.image.copy()

        print(f"✓ Obraz wczytany pomyślnie")
        print(f"  Rozmiar: {self.image.shape}")
        print(f"  Typ: {self.image.dtype}")
        print(f"  Zakres wartości: [{np.min(self.gray_image)} - {np.max(self.gray_image)}]")
        return True

    def show_image(self, title="Obraz"):
        """Wyświetla obraz przy użyciu Matplotlib"""
        if self.image is None:
            print("Błąd: Najpierw wczytaj obraz!")
            return

        plt.figure(figsize=(10, 6))
        if len(self.image.shape) == 3:
            plt.imshow(self.image)
        else:
            plt.imshow(self.image, cmap='gray')
        plt.title(title)
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    def show_histogram(self, image=None, title="Histogram"):
        """Wyświetla histogram obrazu"""
        if image is None:
            if self.gray_image is None:
                print("Błąd: Najpierw wczytaj obraz!")
                return
            image = self.gray_image

        plt.figure(figsize=(10, 4))

        if len(image.shape) == 2:
            plt.hist(image.ravel(), bins=256, range=[0, 256], color='gray', alpha=0.7)
            plt.title(f"{title} - Skala szarości")
        else:
            colors = ('r', 'g', 'b')
            for i, color in enumerate(colors):
                hist = cv2.calcHist([cv2.cvtColor(image, cv2.COLOR_RGB2BGR)], [i], None, [256], [0, 256])
                plt.plot(hist, color=color, alpha=0.7, label=f'Kanał {color.upper()}')
            plt.title(f"{title} - RGB")
            plt.legend()

        plt.xlabel('Wartość piksela')
        plt.ylabel('Częstość')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()

    # ============================================================================
    # CZĘŚĆ A: HISTOGRAM - NORMALIZACJA
    # ============================================================================

    def histogram_stretching(self):
        """Rozszerzenie histogramu (histogram stretching)"""
        if self.gray_image is None:
            print("Błąd: Najpierw wczytaj obraz!")
            return


        min_val = np.min(self.gray_image)
        max_val = np.max(self.gray_image)

        print(f"Minimalna wartość: {min_val}")
        print(f"Maksymalna wartość: {max_val}")


        if max_val > min_val:
            stretched = ((self.gray_image.astype(float) - min_val) *
                         (255.0 / (max_val - min_val))).astype(np.uint8)
        else:
            stretched = self.gray_image.copy()

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        axes[0, 0].imshow(self.gray_image, cmap='gray')
        axes[0, 0].set_title('Oryginalny obraz')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(stretched, cmap='gray')
        axes[0, 1].set_title('Po rozszerzeniu histogramu')
        axes[0, 1].axis('off')

        axes[1, 0].hist(self.gray_image.ravel(), bins=256, range=[0, 256],
                        color='gray', alpha=0.7)
        axes[1, 0].set_title('Histogram oryginalny')
        axes[1, 0].set_xlabel('Wartość piksela')
        axes[1, 0].set_ylabel('Częstość')
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].hist(stretched.ravel(), bins=256, range=[0, 256],
                        color='blue', alpha=0.7)
        axes[1, 1].set_title('Histogram po rozszerzeniu')
        axes[1, 1].set_xlabel('Wartość piksela')
        axes[1, 1].set_ylabel('Częstość')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return stretched

    def histogram_equalization(self):
        """Wyrównanie histogramu (histogram equalization)"""
        if self.gray_image is None:
            print("Błąd: Najpierw wczytaj obraz!")
            return

        equalized = cv2.equalizeHist(self.gray_image)

        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        axes[0, 0].imshow(self.gray_image, cmap='gray')
        axes[0, 0].set_title('Oryginalny obraz')
        axes[0, 0].axis('off')

        axes[0, 1].imshow(equalized, cmap='gray')
        axes[0, 1].set_title('Po wyrównaniu histogramu')
        axes[0, 1].axis('off')

        axes[1, 0].hist(self.gray_image.ravel(), bins=256, range=[0, 256],
                        color='gray', alpha=0.7)
        axes[1, 0].set_title('Histogram oryginalny')
        axes[1, 0].set_xlabel('Wartość piksela')
        axes[1, 0].set_ylabel('Częstość')
        axes[1, 0].grid(True, alpha=0.3)

        axes[1, 1].hist(equalized.ravel(), bins=256, range=[0, 256],
                        color='green', alpha=0.7)
        axes[1, 1].set_title('Histogram po wyrównaniu')
        axes[1, 1].set_xlabel('Wartość piksela')
        axes[1, 1].set_ylabel('Częstość')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return equalized

    # ============================================================================
    # CZĘŚĆ B: BINARYZACJA
    # ============================================================================

    def manual_threshold(self, threshold=None):
        """Binaryzacja z ręcznie ustalonym progiem"""
        if self.gray_image is None:
            print("Błąd: Najpierw wczytaj obraz!")
            return

        if threshold is None:
            print(f"Aktualny zakres wartości pikseli: {np.min(self.gray_image)} - {np.max(self.gray_image)}")
            try:
                threshold = int(input("Podaj próg binaryzacji (0-255): "))
                if threshold < 0 or threshold > 255:
                    print("Próg musi być w zakresie 0-255. Ustawiam domyślny 128.")
                    threshold = 128
            except:
                print("Nieprawidłowa wartość. Ustawiam domyślny próg 128.")
                threshold = 128

        _, binary = cv2.threshold(self.gray_image, threshold, 255, cv2.THRESH_BINARY)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(self.gray_image, cmap='gray')
        axes[0].set_title(f'Oryginalny obraz\nPróg: {threshold}')
        axes[0].axis('off')

        axes[1].imshow(binary, cmap='gray')
        axes[1].set_title(f'Binaryzacja ręczna\nPróg: {threshold}')
        axes[1].axis('off')

        axes[2].hist(self.gray_image.ravel(), bins=256, range=[0, 256],
                     color='gray', alpha=0.7)
        axes[2].axvline(x=threshold, color='red', linestyle='--', linewidth=2,
                        label=f'Próg = {threshold}')
        axes[2].set_title('Histogram z zaznaczonym progiem')
        axes[2].set_xlabel('Wartość piksela')
        axes[2].set_ylabel('Częstość')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        black_pixels = np.sum(binary == 0)
        white_pixels = np.sum(binary == 255)
        total_pixels = binary.size
        print(f"Statystyki binaryzacji:")
        print(f"  Czarne piksele: {black_pixels} ({black_pixels / total_pixels * 100:.1f}%)")
        print(f"  Białe piksele: {white_pixels} ({white_pixels / total_pixels * 100:.1f}%)")

        return binary

    def percent_black_selection(self, percent=None):
        """Procentowa selekcja czarnego (Percent Black Selection)"""
        if self.gray_image is None:
            print("Błąd: Najpierw wczytaj obraz!")
            return

        if percent is None:
            try:
                percent = float(input("Podaj procent pikseli ciemnych (0-100): "))
                if percent < 0 or percent > 100:
                    print("Procent musi być w zakresie 0-100. Ustawiam domyślny 50%.")
                    percent = 50.0
            except:
                print("Nieprawidłowa wartość. Ustawiam domyślny 50%.")
                percent = 50.0

        hist, bins = np.histogram(self.gray_image.ravel(), 256, [0, 256])

        cdf = hist.cumsum()
        cdf_normalized = cdf / cdf[-1]

        target = percent / 100.0
        threshold = np.searchsorted(cdf_normalized, target)

        _, binary = cv2.threshold(self.gray_image, threshold, 255, cv2.THRESH_BINARY)

        print(f"✓ Próg dla {percent}% ciemnych pikseli: {threshold}")

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(self.gray_image, cmap='gray')
        axes[0].set_title(f'Oryginalny obraz\nProcent ciemnych: {percent}%')
        axes[0].axis('off')

        axes[1].imshow(binary, cmap='gray')
        axes[1].set_title(f'Binaryzacja - {percent}% ciemnych\nPróg: {threshold}')
        axes[1].axis('off')

        ax2 = axes[2]
        ax2.hist(self.gray_image.ravel(), bins=256, range=[0, 256],
                 color='gray', alpha=0.3, label='Histogram')
        ax2.axvline(x=threshold, color='red', linestyle='--', linewidth=2,
                    label=f'Próg = {threshold}')

        ax2_twin = ax2.twinx()
        ax2_twin.plot(bins[:-1], cdf_normalized * 100, 'b-', linewidth=2,
                      label='Dystrybuanta (%)')
        ax2_twin.axhline(y=percent, color='green', linestyle=':', linewidth=2,
                         label=f'Cel: {percent}%')

        ax2.set_xlabel('Wartość piksela')
        ax2.set_ylabel('Częstość', color='gray')
        ax2_twin.set_ylabel('Dystrybuanta (%)', color='b')

        lines1, labels1 = ax2.get_legend_handles_labels()
        lines2, labels2 = ax2_twin.get_legend_handles_labels()
        ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper left')

        ax2.set_title('Histogram z dystrybuantą')
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        actual_percent = (np.sum(self.gray_image < threshold) / self.gray_image.size) * 100
        print(f"Rzeczywisty procent ciemnych pikseli: {actual_percent:.1f}%")

        return binary, threshold

    def mean_iterative_selection(self, max_iterations=100, tolerance=1):
        """Selekcja iteratywna średniej (Mean Iterative Selection)"""
        if self.gray_image is None:
            print("Błąd: Najpierw wczytaj obraz!")
            return

        threshold = np.mean(self.gray_image)
        print(f"Początkowy próg (średnia): {threshold:.2f}")

        for i in range(max_iterations):
            foreground = self.gray_image[self.gray_image >= threshold]
            background = self.gray_image[self.gray_image < threshold]

            if len(foreground) == 0 or len(background) == 0:
                break

            mean_foreground = np.mean(foreground)
            mean_background = np.mean(background)

            new_threshold = (mean_foreground + mean_background) / 2.0

            if abs(new_threshold - threshold) < tolerance:
                threshold = new_threshold
                print(f"✓ Zbieżność osiągnięta po {i + 1} iteracjach")
                break

            threshold = new_threshold

        threshold = int(round(threshold))
        print(f"Końcowy próg: {threshold}")

        _, binary = cv2.threshold(self.gray_image, threshold, 255, cv2.THRESH_BINARY)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(self.gray_image, cmap='gray')
        axes[0].set_title('Oryginalny obraz')
        axes[0].axis('off')

        axes[1].imshow(binary, cmap='gray')
        axes[1].set_title(f'Binaryzacja iteratywna\nPróg: {threshold}')
        axes[1].axis('off')

        hist, bins = np.histogram(self.gray_image.ravel(), 256, [0, 256])
        axes[2].bar(bins[:-1], hist, width=1, color='gray', alpha=0.7)
        axes[2].axvline(x=threshold, color='red', linestyle='--', linewidth=2,
                        label=f'Próg = {threshold}')

        axes[2].fill_between(bins[:-1], hist, where=bins[:-1] < threshold,
                             color='blue', alpha=0.3, label='Tło')
        axes[2].fill_between(bins[:-1], hist, where=bins[:-1] >= threshold,
                             color='orange', alpha=0.3, label='Obiekt')

        axes[2].set_title('Histogram z podziałem na klasy')
        axes[2].set_xlabel('Wartość piksela')
        axes[2].set_ylabel('Częstość')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return binary, threshold

    def entropy_selection(self):
        """Selekcja entropii (Entropy Selection) - dodatkowa metoda"""
        if self.gray_image is None:
            print("Błąd: Najpierw wczytaj obraz!")
            return

        print("Obliczanie optymalnego progu metodą entropii...")

        hist, _ = np.histogram(self.gray_image.ravel(), 256, [0, 256])
        hist = hist.astype(float) / hist.sum()

        max_entropy = -1
        best_threshold = 0

        for t in range(1, 255):
            p_background = hist[:t].sum()
            p_foreground = hist[t:].sum()

            if p_background == 0 or p_foreground == 0:
                continue

            hist_background = hist[:t] / p_background
            entropy_background = -np.sum(hist_background * np.log2(hist_background + 1e-10))

            hist_foreground = hist[t:] / p_foreground
            entropy_foreground = -np.sum(hist_foreground * np.log2(hist_foreground + 1e-10))

            total_entropy = entropy_background + entropy_foreground

            if total_entropy > max_entropy:
                max_entropy = total_entropy
                best_threshold = t

        print(f"✓ Próg optymalny (entropia): {best_threshold}")
        print(f"  Maksymalna entropia: {max_entropy:.4f}")

        _, binary = cv2.threshold(self.gray_image, best_threshold, 255, cv2.THRESH_BINARY)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(self.gray_image, cmap='gray')
        axes[0].set_title('Oryginalny obraz')
        axes[0].axis('off')

        axes[1].imshow(binary, cmap='gray')
        axes[1].set_title(f'Binaryzacja entropii\nPróg: {best_threshold}')
        axes[1].axis('off')

        entropies = []
        thresholds = list(range(1, 255))

        for t in thresholds:
            p_background = hist[:t].sum()
            p_foreground = hist[t:].sum()

            if p_background == 0 or p_foreground == 0:
                entropies.append(0)
                continue

            hist_background = hist[:t] / p_background
            entropy_background = -np.sum(hist_background * np.log2(hist_background + 1e-10))

            hist_foreground = hist[t:] / p_foreground
            entropy_foreground = -np.sum(hist_foreground * np.log2(hist_foreground + 1e-10))

            entropies.append(entropy_background + entropy_foreground)

        axes[2].plot(thresholds, entropies, 'b-', linewidth=2)
        axes[2].axvline(x=best_threshold, color='red', linestyle='--', linewidth=2,
                        label=f'Optymalny próg: {best_threshold}')
        axes[2].plot(best_threshold, max_entropy, 'ro', markersize=8)
        axes[2].set_title('Entropia w funkcji progu')
        axes[2].set_xlabel('Próg binaryzacji')
        axes[2].set_ylabel('Entropia')
        axes[2].legend()
        axes[2].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

        return binary, best_threshold

    def menu(self):
        """Główne menu aplikacji"""
        while True:
            print("\n" + "=" * 60)
            print("ZAawansowane Przetwarzanie Obrazów - Projekt")
            print("=" * 60)

            if self.image is not None:
                print(f"Aktualny obraz: {self.image.shape}")
                if self.gray_image is not None:
                    print(f"Zakres szarości: {np.min(self.gray_image)} - {np.max(self.gray_image)}")
            else:
                print("Brak wczytanego obrazu")

            print("\nA. HISTOGRAM")
            print("  1. Rozszerzenie histogramu (histogram stretching)")
            print("  2. Wyrównanie histogramu (histogram equalization)")

            print("\nB. BINARYZACJA")
            print("  3. Binaryzacja ręczna (manual threshold)")
            print("  4. Procentowa selekcja czarnego (Percent Black Selection)")
            print("  5. Selekcja iteratywna średniej (Mean Iterative Selection)")
            print("  6. Selekcja entropii (Entropy Selection) - dodatkowa")
            print("  7. Pokaż histogram bieżącego obrazu")
            print("  8. Pokaż bieżący obraz")

            print("\n0. Wczytaj nowy obraz")
            print("S. Zapisz bieżący obraz")
            print("Q. Wyjście")

            choice = input("\nWybierz opcję: ").upper()

            if choice == 'Q':
                print("Do widzenia!")
                cv2.destroyAllWindows()
                break
            elif choice == '0':
                self.load_image()
            elif choice == 'S':
                if self.image is not None:
                    filename = input("Podaj nazwę pliku do zapisania (np. wynik.jpg): ")
                    if len(self.image.shape) == 3:
                        image_to_save = cv2.cvtColor(self.image, cv2.COLOR_RGB2BGR)
                    else:
                        image_to_save = self.image
                    cv2.imwrite(filename, image_to_save)
                    print(f"Obraz zapisany jako {filename}")
                else:
                    print("Błąd: Brak obrazu do zapisania!")
            elif choice == '1':
                self.histogram_stretching()
            elif choice == '2':
                self.histogram_equalization()
            elif choice == '3':
                self.manual_threshold()
            elif choice == '4':
                self.percent_black_selection()
            elif choice == '5':
                self.mean_iterative_selection()
            elif choice == '6':
                self.entropy_selection()
            elif choice == '7':
                self.show_histogram()
            elif choice == '8':
                self.show_image()
            else:
                print("Nieprawidłowy wybór!")


def main():
    processor = ImageProcessor()

    processor.menu()


if __name__ == "__main__":
    main()