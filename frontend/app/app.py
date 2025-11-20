import reflex as rx
from app.states.upload_state import UploadState


def photo_thumbnail(img_src: str) -> rx.Component:
    """A single photo thumbnail in the grid."""
    return rx.el.div(
        rx.image(
            src=img_src,
            class_name="aspect-square w-full h-full object-cover rounded-md transition-transform group-hover:scale-105",
        ),
        class_name="relative overflow-hidden rounded-lg shadow-sm group",
    )


def photo_grid() -> rx.Component:
    """The grid of photo previews."""
    return rx.el.div(
        rx.el.h3(
            "Uploaded Photos", class_name="text-lg font-semibold text-gray-700 mb-4"
        ),
        rx.el.div(
            rx.foreach(UploadState.image_previews, photo_thumbnail),
            class_name="grid grid-cols-3 sm:grid-cols-4 md:grid-cols-6 lg:grid-cols-8 gap-4",
        ),
    )


def upload_placeholder() -> rx.Component:
    """The placeholder for the upload area when no photos are uploaded."""
    return rx.el.div(
        rx.icon("cloud_upload", class_name="w-12 h-12 text-gray-400 mb-4"),
        rx.el.h3(
            "Drag & Drop Photos", class_name="text-xl font-semibold text-gray-800"
        ),
        rx.el.p("or click to browse", class_name="text-gray-500 mt-1"),
        rx.el.p(
            f"Up to {UploadState.MAX_FILES} images",
            class_name="text-xs text-gray-400 mt-4",
        ),
        class_name="flex flex-col items-center justify-center p-8",
    )


def upload_area() -> rx.Component:
    """The main drag and drop upload component."""
    return rx.upload.root(
        rx.cond(UploadState.photo_count > 0, photo_grid(), upload_placeholder()),
        id="upload-area",
        multiple=True,
        accept={
            "image/png": [".png"],
            "image/jpeg": [".jpg", ".jpeg"],
            "image/webp": [".webp"],
        },
        max_files=UploadState.MAX_FILES,
        on_drop=UploadState.handle_upload,
        border="2px dashed #d1d5db",
        padding="1rem",
        class_name="w-full rounded-xl transition-colors hover:border-blue-500 bg-white",
    )


def header() -> rx.Component:
    """The main header of the application."""
    return rx.el.header(
        rx.el.div(
            rx.el.h1("Photo Clustering", class_name="text-2xl font-bold text-gray-800"),
            rx.el.div(
                rx.el.p(
                    f"{UploadState.photo_count} / {UploadState.MAX_FILES} photos",
                    class_name=rx.cond(
                        UploadState.photo_count >= UploadState.MAX_FILES,
                        "text-sm font-medium text-red-500",
                        "text-sm font-medium text-gray-600",
                    ),
                ),
                rx.el.button(
                    rx.icon("trash-2", class_name="w-4 h-4 mr-2"),
                    "Clear",
                    on_click=UploadState.clear_photos,
                    class_name="flex items-center text-sm px-3 py-1.5 bg-gray-100 text-gray-700 rounded-md hover:bg-gray-200 transition-colors",
                ),
                class_name="flex items-center gap-4",
            ),
            class_name="container mx-auto flex items-center justify-between",
        ),
        class_name="py-4 border-b border-gray-200 bg-white/80 backdrop-blur-sm sticky top-0 z-10",
    )


def progress_bar() -> rx.Component:
    """A progress bar that shows clustering progress."""
    return rx.el.div(
        rx.el.div(
            class_name="bg-blue-500 h-1.5 rounded-full transition-all duration-300",
            style={"width": UploadState.clustering_progress.to_string() + "%"},
        ),
        class_name="w-full bg-gray-200 rounded-full h-1.5",
    )


def upload_progress_bar() -> rx.Component:
    """A progress bar that shows upload progress."""
    return rx.el.div(
        rx.el.div(
            class_name="bg-green-500 h-1.5 rounded-full transition-all duration-300",
            style={"width": UploadState.upload_progress.to_string() + "%"},
        ),
        class_name="w-full bg-gray-200 rounded-full h-1.5",
    )


def action_footer() -> rx.Component:
    """The footer with the main action button and progress bar."""
    return rx.el.footer(
        rx.el.div(
            rx.el.div(
                rx.cond(
                    UploadState.processing | UploadState.uploading,
                    rx.el.div(
                        rx.el.p(
                            UploadState.status_message,
                            class_name="text-sm font-medium text-gray-600 mb-2",
                        ),
                        rx.cond(
                            UploadState.uploading,
                            upload_progress_bar(),
                            progress_bar(),
                        ),
                        class_name="w-full max-w-sm",
                    ),
                    rx.el.div(),
                ),
                class_name="flex-grow flex items-center",
            ),
            rx.el.button(
                rx.el.div(
                    "Clusterize Photos",
                    rx.icon("arrow-right", class_name="ml-2 w-4 h-4"),
                    class_name="flex items-center",
                ),
                on_click=UploadState.start_clustering,
                disabled=~UploadState.can_cluster,
                class_name="px-8 py-3 font-semibold text-white rounded-lg shadow-md transition-all duration-300 bg-gradient-to-r from-blue-500 to-indigo-600 hover:from-blue-600 hover:to-indigo-700 disabled:opacity-50 disabled:cursor-not-allowed disabled:shadow-none",
            ),
            class_name="container mx-auto flex justify-between items-center",
        ),
        class_name="py-4 border-t border-gray-200 bg-white/80 backdrop-blur-sm sticky bottom-0 z-10",
    )


def index() -> rx.Component:
    """The main page of the application."""
    return rx.el.main(
        header(),
        rx.el.div(
            upload_area(), class_name="container mx-auto p-4 sm:p-6 md:p-8 flex-grow"
        ),
        action_footer(),
        class_name="font-['Raleway'] bg-gray-50 min-h-screen flex flex-col",
    )


app = rx.App(
    theme=rx.theme(appearance="light"),
    head_components=[
        rx.el.link(rel="preconnect", href="https://fonts.googleapis.com"),
        rx.el.link(rel="preconnect", href="https://fonts.gstatic.com", cross_origin=""),
        rx.el.link(
            href="https://fonts.googleapis.com/css2?family=Raleway:wght@400;500;600;700&display=swap",
            rel="stylesheet",
        ),
    ],
)
app.add_page(index, route="/")


def cluster_card(images: rx.Var[list[str]], cluster_id: rx.Var[int]) -> rx.Component:
    """A card that displays the photos within a single cluster."""
    return rx.el.div(
        rx.el.div(
            rx.el.div(
                rx.input(
                    value=UploadState.cluster_names[cluster_id],
                    on_change=lambda val: UploadState.set_cluster_name(cluster_id, val),
                    class_name="text-lg font-semibold text-gray-800 border-none focus:ring-0 bg-transparent w-full",
                ),
                rx.el.p(
                    images.length().to_string() + " photos",
                    class_name="text-sm text-gray-500",
                ),
                class_name="flex-grow",
            ),
            rx.el.button(
                rx.icon("cloud_download", class_name="w-4 h-4 mr-2"),
                "Download Cluster",
                on_click=lambda: UploadState.download_cluster(cluster_id),
                class_name="flex items-center text-sm px-3 py-1.5 bg-blue-50 text-blue-600 rounded-md hover:bg-blue-100 transition-colors font-semibold",
            ),
            class_name="flex items-center justify-between pb-4 border-b",
        ),
        rx.el.div(
            rx.foreach(
                images,
                lambda img_src: rx.el.div(
                    rx.image(
                        src=img_src,
                        class_name="aspect-square w-full h-full object-cover rounded-md",
                    ),
                    class_name="relative overflow-hidden rounded-lg shadow-sm",
                ),
            ),
            class_name="grid grid-cols-4 sm:grid-cols-6 md:grid-cols-8 lg:grid-cols-10 gap-2 pt-4",
        ),
        class_name="bg-white p-4 rounded-xl shadow-sm border border-gray-100",
    )


def results_header() -> rx.Component:
    """The header for the results page."""
    return rx.el.header(
        rx.el.div(
            rx.el.h1(
                "Clustering Results", class_name="text-2xl font-bold text-gray-800"
            ),
            rx.el.div(
                rx.el.button(
                    rx.icon("download", class_name="w-4 h-4 mr-2"),
                    "Download Grouped Photos",
                    on_click=UploadState.download_all_grouped,
                    class_name="flex items-center text-sm px-4 py-2 bg-blue-600 text-white rounded-md hover:bg-blue-700 transition-colors font-semibold shadow-sm mr-4",
                ),
                rx.el.a(
                    rx.icon("arrow-left", class_name="w-4 h-4 mr-2"),
                    "Start Over",
                    href="/",
                    on_click=UploadState.clear_photos,
                    class_name="flex items-center text-sm px-4 py-2 bg-gray-100 text-gray-700 rounded-md hover:bg-gray-200 transition-colors font-semibold",
                ),
                class_name="flex items-center",
            ),
            class_name="container mx-auto flex items-center justify-between",
        ),
        class_name="py-4 border-b border-gray-200 bg-white/80 backdrop-blur-sm sticky top-0 z-10",
    )


def results() -> rx.Component:
    """The results page displaying the photo clusters."""
    return rx.el.main(
        results_header(),
        rx.el.div(
            rx.cond(
                UploadState.photo_count == 0,
                rx.el.div(
                    rx.el.p("No photos to display. Please upload some images first."),
                    rx.el.a("Go to Upload", href="/", class_name="mt-4 text-blue-500"),
                    class_name="text-center text-gray-600 p-16",
                ),
                rx.el.div(
                    rx.foreach(
                        UploadState.sorted_clusters,
                        lambda item: cluster_card(item[1], item[0]),
                    ),
                    class_name="space-y-6",
                ),
            ),
            class_name="container mx-auto p-4 sm:p-6 md:p-8",
        ),
        class_name="font-['Raleway'] bg-gray-50 min-h-screen",
    )


app.add_page(results, route="/results")