import os
import random
import hashlib
import pandas as pd

SEED = 42
random.seed(SEED)

print("=" * 85)
print("⚙️ GENERADOR DE ADAPTACIÓN INSTITUCIONAL DISJUNTA FISI-UNMSM (n=100)")
print("=" * 85)

# 1. Verificar que el conjunto de prueba ciega FISI (n=200) esté intacto
ruta_test_fisi = "data/raw/fisi_synthetic_200.csv"
if not os.path.exists(ruta_test_fisi):
    raise FileNotFoundError(f"No se encontró {ruta_test_fisi}. Asegúrate de tenerlo en data/raw/.")

df_fisi_test = pd.read_csv(ruta_test_fisi, encoding="utf-8")
asuntos_test_existentes = set(df_fisi_test['asunto'].astype(str).str.strip().str.lower())
cuerpos_test_existentes = set(df_fisi_test['cuerpo'].astype(str).str.strip().str.lower())

print(f"🔒 Conjunto de Prueba Ciega FISI preservado: {len(df_fisi_test)} registros ({ruta_test_fisi})")

# ------------------------------------------------------------------------------
# DICCIONARIOS DISJUNTOS EXCLUSIVOS PARA ADAPTACIÓN FEW-SHOT (n=100)
# Temas distintos al test: SUM, Correo @unmsm.edu.pe, Moodle/Aula Virtual, Biblioteca
# ------------------------------------------------------------------------------

SALUDOS_ADAPT = [
    "Estimado(a) alumno(a) de la FISI,",
    "Distinguido(a) integrante de la comunidad universitaria,",
    "Estimado usuario del ecosistema digital UNMSM,",
    "Atención estudiante matriculado en el semestre 2026-II,",
    "Estimado(a) investigador(a) y docente FISI,"
]

ENTIDADES_ADAPT = [
    "la Oficina General de Tecnologías de la Información (OGTI - UNMSM)",
    "la Administración del Sistema Único de Matrícula (SUM)",
    "la Coordinación del Aula Virtual Moodle FISI",
    "el Sistema de Bibliotecas y Repositorio Institucional UNMSM",
    "la Unidad de Soporte de Identidad Digital @unmsm.edu.pe"
]

ASUNTOS_PHISH_ADAPT = [
    "[SUM UNMSM] Bloqueo preventivo de matrícula por validación pendiente",
    "[CORREO @unmsm.edu.pe] Migración obligatoria de buzón institucional",
    "[AULA VIRTUAL FISI] Suspensión de acceso a cursos virtuales 2026-II",
    "[BIBLIOTECA UNMSM] Regularización de multa pendiente para evitar retención",
    "[IDENTIDAD DIGITAL] Renueve su token de autenticación institucional hoy"
]

ACCIONES_PHISH_ADAPT = [
    "ha programado la desactivación temporal de su cuenta @unmsm.edu.pe en 24 horas. Confirme su identidad institucional ingresando al siguiente enlace seguro:",
    "detectó un conflicto de sincronización en su ficha de matrícula del SUM. Valide su usuario y clave en el portal externo de respaldo:",
    "requiere que actualice su contraseña del Aula Virtual Moodle antes del cierre del servidor. Complete la verificación aquí:",
    "informa que su acceso a bases de datos IEEE y Scopus será revocado por falta de validación. Reactive su perfil en la siguiente dirección:",
    "emitió una notificación de seguridad por inicio de sesión desde una ubicación desconocida. Cancele la alerta ingresando inmediatamente a:"
]

URLS_PHISH_ADAPT = [
    "http://validacion-sum-unmsm.net/acceso",
    "http://migracion-correo-unmsm.org/login",
    "http://aula-virtual-fisi-soporte.com/verificar",
    "http://ogti-unmsm-seguridad.info/token",
    "http://biblioteca-unmsm-renovar.cloud/perfil"
]

ASUNTOS_HAM_ADAPT = [
    "Cronograma oficial de matrícula extemporánea y rectificación 2026-II",
    "Capacitación gratuita en uso de bases de datos IEEE Xplore y Scopus",
    "Mantenimiento programado del Aula Virtual Moodle este domingo",
    "Publicación de sílabos y horarios oficiales de la EP Ingeniería de Sistemas",
    "Invitación a charla informativa sobre movilidad académica internacional"
]

CUERPOS_HAM_ADAPT = [
    "Se comunica a los estudiantes de pregrado que el calendario oficial para realizar trámites de rectificación de matrícula a través del portal regular del SUM ya se encuentra publicado en la web de la facultad.",
    "El Sistema de Bibliotecas invita a toda la comunidad de la FISI a participar en el taller virtual sobre búsqueda bibliográfica y gestores de referencias para tesis de pregrado.",
    "Informamos que se realizará una ventana de mantenimiento preventivo en los servidores del Aula Virtual durante la madrugada del domingo. No se requiere ninguna acción por parte de los usuarios.",
    "La Dirección de Escuela pone a disposición de los alumnos los sílabos actualizados de las asignaturas obligatorias y electivas correspondientes al presente ciclo académico."
]

FIRMAS_ADAPT = [
    "Atentamente,\nOficina de Soporte Digital - FISI UNMSM",
    "Saludos cordiales,\nAdministración de Plataformas Académicas UNMSM",
    "Atte.\nCoordinación Académica de Pregrado - FISI"
]

# ------------------------------------------------------------------------------
# GENERACIÓN DE 100 REGISTROS ÚNICOS (50 PHISHING + 50 HAM)
# ------------------------------------------------------------------------------
correos_adapt = []
hashes_reg = set()
asuntos_reg = set()
cuerpos_reg = set()

total_adapt = 100
phish_n = 0
ham_n = 0

while len(correos_adapt) < total_adapt:
    es_phish = 1 if len(correos_adapt) % 2 == 0 else 0
    saludo = random.choice(SALUDOS_ADAPT)
    entidad = random.choice(ENTIDADES_ADAPT)
    firma = random.choice(FIRMAS_ADAPT)

    if es_phish == 1:
        phish_n += 1
        asunto = f"{random.choice(ASUNTOS_PHISH_ADAPT)} (Ref. A-{phish_n:03d})"
        accion = random.choice(ACCIONES_PHISH_ADAPT)
        url = random.choice(URLS_PHISH_ADAPT)
        cuerpo = f"{saludo}\n\n{entidad} {accion}\n{url}\n\n{firma}"
        id_correo = f"ES_FISI_ADAPT_PHISH_{phish_n:03d}"
    else:
        ham_n += 1
        asunto = f"{random.choice(ASUNTOS_HAM_ADAPT)} (Aviso A-{ham_n:03d})"
        cuerpo_base = random.choice(CUERPOS_HAM_ADAPT)
        cuerpo = f"{saludo}\n\n{entidad} informa:\n{cuerpo_base}\n\n{firma}"
        id_correo = f"ES_FISI_ADAPT_HAM_{ham_n:03d}"

    txt_norm = f"{asunto} {cuerpo}".strip().lower()
    h_md5 = hashlib.md5(txt_norm.encode("utf-8")).hexdigest()

    if (
        h_md5 not in hashes_reg
        and asunto.lower() not in asuntos_reg
        and cuerpo.lower() not in cuerpos_reg
        and asunto.lower() not in asuntos_test_existentes
        and cuerpo.lower() not in cuerpos_test_existentes
    ):
        hashes_reg.add(h_md5)
        asuntos_reg.add(asunto.lower())
        cuerpos_reg.add(cuerpo.lower())
        correos_adapt.append({
            "id_correo": id_correo,
            "asunto": asunto,
            "cuerpo": cuerpo,
            "idioma": "es",
            "etiqueta": es_phish,
            "origen": "FISI-Adaptation-100"
        })

df_adapt = pd.DataFrame(correos_adapt)
os.makedirs("data/processed", exist_ok=True)
df_adapt.to_csv("data/processed/fisi_adaptation_100.csv", index=False, encoding="utf-8")
df_fisi_test.to_csv("data/processed/fisi_consistencia_test.csv", index=False, encoding="utf-8")

print("-" * 85)
print(f"✅ Conjunto de Adaptación FISI generado: {len(df_adapt)} registros -> 'data/processed/fisi_adaptation_100.csv'")
print(f"   • Phishing (1): {(df_adapt['etiqueta'] == 1).sum()} | Ham (0): {(df_adapt['etiqueta'] == 0).sum()}")
print(f"   • Solapamiento con Prueba Ciega FISI (n=200): 0 registros (100% disjunto)")
print("=" * 85)
