# ROG-PRODUCT — Incident Intelligence

**Status:** Proposed, v0.1.0-draft | **Scope:** MVP | **Language:** Spanish (identifiers and APIs in English)

Las palabras MUST, MUST NOT, SHOULD y MAY indican requisitos obligatorios, prohibiciones, recomendaciones y opciones respectivamente. Los límites numéricos son objetivos iniciales de aceptación, no resultados medidos. La implementación no se autoriza a ampliar el alcance por la existencia de infraestructura previa.

## 1. Problema y usuario

Durante incidentes de APIs, microservicios e integraciones, el operador necesita reunir eventos de múltiples fuentes, distinguir síntomas de causas, identificar cambios recientes y consultar procedimientos aplicables. La información está fragmentada y las relaciones temporales no demuestran causalidad. Un diagnóstico incorrecto puede inducir una intervención peligrosa.

Usuario primario: ingeniero on-call de backend, SRE, DevOps o integraciones. Usuario secundario: incident lead que revisa y comparte una investigación. Comprador potencial: responsable de ingeniería/operaciones que necesita investigación privada y trazable. Esta última hipótesis comercial aún no está validada.

Job to be done: «Cuando una alerta indica una degradación, quiero investigar sus causas usando los datos disponibles, saber qué evidencia respalda cada hipótesis y decidir qué verificar o hacer después, sin entregar datos internos a un proveedor externo». 

## 2. Propuesta y límites

RAG Ops Guard MUST convertir un incidente delimitado en una investigación persistente, reproducible y revisable. MUST ser capaz de terminar sin un diagnóstico concluyente. MUST conservar procedencia, contradicciones y limitaciones. MUST trabajar con herramientas de solo lectura respecto de sistemas externos. El usuario conserva la autoridad de declarar la causa raíz, ejecutar acciones y cerrar el incidente.

No es un sistema de monitoreo, un APM, un SIEM, un sistema de tickets ni un motor de remediación. No pretende sustituir las herramientas de observabilidad. El RAG es un proveedor de conocimiento, no el producto ni una fuente de verdad sobre el estado actual de un sistema.

## 3. Flujo del usuario

| ID | Historia | Resultado observable |
|---|---|---|
| US-01 | Crear un caso desde una alerta o descripción | Caso con identificador, servicio, entorno y ventana temporal |
| US-02 | Adjuntar logs, trazas, métricas, cambios y documentación | Inventario de fuentes con estado de importación y cobertura |
| US-03 | Iniciar una investigación | Plan acotado, pasos, hipótesis y actividad visible |
| US-04 | Inspeccionar evidencia | Fragmento original, origen, instante, fuente y relación con hipótesis |
| US-05 | Agregar información o responder una aclaración | Nueva investigación vinculada sin alterar resultados históricos |
| US-06 | Revisar diagnóstico y recomendaciones | Informe con hechos, hipótesis, contradicciones, incógnitas y runbooks |
| US-07 | Exportar y cerrar caso | Informe exportable; cierre explícito por un usuario autorizado |
| US-08 | Cancelar investigación | Se detienen nuevas operaciones; resultados parciales auditables |

## 4. UX mínima

- **Cases:** listado, búsqueda simple, estado, creación, reapertura y archivo lógico.
- **Incident workspace:** resumen, fuentes, timeline, hipótesis, actividad, informe. Las evidencias se abren desde las hipótesis. La interfaz no necesita un grafo interactivo.
- **Knowledge:** carga de Markdown/TXT, versiones y estado de indexación. Separar documentación reutilizable de material privado del incidente.
- **Runtime:** salud de proveedores y configuración efectiva, sin exposición de secretos. Mostrar modelos, límites y alcance de investigación.

El chat es opcional: si existe, las preguntas se vinculan a un caso y no modifican hechos ni conclusiones sin un nuevo evento explícito. No crear otro agente para la interfaz.

## 5. Resultado y valor

El informe MUST separar observaciones, inferencias, hipótesis contradichas y desconocidos. Una recomendación MUST indicar sus precondiciones, riesgos y si existe un procedimiento autorizado. Si no existe runbook aplicable, solo se sugieren verificaciones de lectura o escalamiento.

North star experimental: reducción del tiempo hasta un diagnóstico útil y revisable frente a la investigación manual del mismo caso, sin aumentar afirmaciones sin soporte ni recomendaciones inseguras. Medir con escenarios reproducibles y posterior estudio de usuarios; no prometer reducción de MTTR hasta disponer de evidencia real.

## 6. Distribución y no objetivos

Primera beta: self-hosted, un workspace privado por instalación, múltiples incidentes; reutilizar límites de tenant existentes sin vender aún SaaS multiempresa. Perfil local de referencia documentado, sin cuenta AWS ni credenciales externas obligatorias. El despliegue real en AWS es una evolución diferenciada que exige sus propios gates de aislamiento.

Excluidos: remediación automática, monitorización continua, alerting, colaboración en tiempo real, conectores ilimitados, billing, observabilidad propia, PDF/OCR y entrenamiento de modelos. No introducir nuevas dependencias de infraestructura sin requerimiento funcional o evidencia de medición.
