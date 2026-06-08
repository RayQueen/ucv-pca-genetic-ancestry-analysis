import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Carga de datos desde el archivo csv a un dataframe (Matriz de genotipos)
g = pd.read_csv('datos_genotipo.csv', index_col=0)

# Calculo de la frecuencia del alelo variante p_j por cada columna j
p = []
for j in g.columns:
    p.append((g[j].sum()) / (2 * g.shape[0]))

    # Si un SNP es constante (0 o 1), la columna se descarta para evitar singularidades
    if p[-1] == 0 or p[-1] == 1:
        del p[-1]                           # Eliminar la frecuencia del alelo variante de la lista
        g.drop(columns=[j], inplace=True)   # Eliminar la columna del dataframe

# Normalización de la matriz de genotipos
g_norm = (g - 2 * np.array(p)) / np.sqrt(2 * np.array(p) * (1 - np.array(p)))

# Factorizacion SVD de la matriz normalizada
U, S, Vt = np.linalg.svd(g_norm, full_matrices=False)

# Obtencion de las coordenadas de los individuos en el espacio PCA
pca_coordinates = U[:, :] * S[:]

# Grafico de los individuos en el espacio PCA
plt.figure(figsize=(10, 6))
plt.scatter(pca_coordinates[:, 0], pca_coordinates[:, 1], alpha=0.5)
plt.title('PCA de Ancestría Genética')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.grid()
plt.show()