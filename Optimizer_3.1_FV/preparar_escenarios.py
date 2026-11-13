import os
import random

# Carpetas de entrada y salida actualizadas según tu plan
input_dir = 'mineblocksold'
output_dir = 'mineblocks'

# Crea la carpeta de salida si no existe (aunque ya la creaste con bash)
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

archivos_procesados = 0

for filename in os.listdir(input_dir):
    if filename.endswith('.mod'):
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename)

        with open(input_path, 'r') as infile, open(output_path, 'w') as outfile:
            for line in infile:
                line = line.strip()
                if not line:
                    continue
                
                # --- LÓGICA DE TIPO DE ROCA ---
                # Asignación aleatoria entre A y B para cumplir con las proporciones de la planta
                tipo_roca = random.choice(['A', 'B'])
                
                # Escribir la línea original + la nueva columna
                outfile.write(f"{line},{tipo_roca}\n")
        
        archivos_procesados += 1

print(f"¡Listo! Se procesaron {archivos_procesados} archivos.")
print(f"Los escenarios modificados están listos en la carpeta: '{output_dir}'")
