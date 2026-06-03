import os
import time
import cv2
import numpy as np
import base64
import urllib.request
import streamlit as st
import json
from svgpathtools import svg2paths
from vtracer import convert_image_to_svg_py

# Set page configuration with a modern dark theme and layout
st.set_page_config(
    page_title="Handicraft Image-to-SVG Vectorizer",
    page_icon="🎨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize Session State to prevent layout shaking and retain generated assets
if "svg_generated" not in st.session_state:
    st.session_state.svg_generated = False
    st.session_state.svg_bytes = None
    st.session_state.path_count = 0
    st.session_state.svg_node_count = 0
    st.session_state.svg_filename = ""
    st.session_state.svg_width = 500
    st.session_state.svg_height = 500

# Custom premium styling rules using CSS injection
st.markdown("""
<style>
    .reportview-container {
        background: #0e1117;
    }
    .main-header {
        font-family: 'Helvetica Neue', Helvetica, Arial, sans-serif;
        font-weight: 800;
        color: #ff4b4b;
        text-align: center;
        margin-bottom: 10px;
    }
    .sub-header {
        text-align: center;
        color: #a3a8b4;
        margin-bottom: 30px;
    }
    .metric-card {
        background-color: #1e222b;
        padding: 15px;
        border-radius: 10px;
        border-left: 5px solid #ff4b4b;
        margin: 10px 0px;
    }
    .metric-title {
        font-size: 0.9rem;
        color: #808495;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: bold;
        color: #ffffff;
    }
    .troubleshoot-box {
        background-color: #1e1518;
        border: 1px solid #ff4b4b;
        border-radius: 8px;
        padding: 12px;
        margin-top: 15px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1 class='main-header'>🎨 Handicraft Image-to-SVG Vectorizer</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Extract line art from your sketches/images, analyze path structures, and export highly optimized vector graphics (SVG) in real-time.</p>", unsafe_allow_html=True)

# Helper to reset generated state when input changes
def reset_generation_state():
    st.session_state.svg_generated = False
    st.session_state.svg_bytes = None
    st.session_state.path_count = 0
    st.session_state.svg_node_count = 0
    st.session_state.svg_filename = ""

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.header("⚙️ Adjustment Controls")

st.sidebar.subheader("1. Line Art Extraction")
# Clear state when controls are adjusted to ensure the editor stays aligned
resize_scale = st.sidebar.slider("Image Resize Scale (for smoothing)", 1.0, 3.0, 2.0, 0.5, on_change=reset_generation_state)
bilateral_d = st.sidebar.slider("Bilateral Filter Diameter (Edge Preservation)", 3, 15, 9, 2, on_change=reset_generation_state)
canny_low = st.sidebar.slider("Canny Threshold 1 (Low)", 5, 100, 10, 5, on_change=reset_generation_state)
canny_high = st.sidebar.slider("Canny Threshold 2 (High)", 30, 250, 70, 5, on_change=reset_generation_state)
dilate_iter = st.sidebar.slider("Line Thicken Thickness (Dilate)", 0, 3, 1, 1, on_change=reset_generation_state)

# Updated Sidebar Defaults for Node Simplification
st.sidebar.subheader("2. Vectorization (VTracer Parameters)")
speckle_filter = st.sidebar.slider("Filter Speckle", 1, 50, 10, on_change=reset_generation_state) # Higher = less noise
color_precision = st.sidebar.slider("Color Precision", 1, 8, 4, on_change=reset_generation_state) # Lower = simplified color
corner_threshold = st.sidebar.slider("Corner Threshold (Degrees)", 10, 90, 65, on_change=reset_generation_state) # Higher = fewer corners
length_threshold = st.sidebar.slider("Spline Segment Length Limit", 2, 25, 15, on_change=reset_generation_state) # Higher = longer segments
splice_threshold = st.sidebar.slider("Spline Splicing Angle Limit", 10, 90, 60, on_change=reset_generation_state)

# ----------------- MAIN APP WORKFLOW -----------------
st.subheader("📥 Input Image Source")
uploaded_file = st.file_uploader("Upload Sketch / Handicraft Image", type=["png", "jpg", "jpeg"], on_change=reset_generation_state)
img_url = st.text_input("Or paste an Image URL", on_change=reset_generation_state)

img_rgb = None

if uploaded_file is not None:
    try:
        # Read uploaded image
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        img_rgb = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
    except Exception as e:
        st.error(f"Error reading uploaded file: {e}")

elif img_url:
    try:
        # Request headers to mimic browser and bypass basic hotlink protections
        req = urllib.request.Request(
            img_url, 
            headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
        )
        with urllib.request.urlopen(req) as response:
            file_bytes = np.asarray(bytearray(response.read()), dtype=np.uint8)
            img_rgb = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            img_rgb = cv2.cvtColor(img_rgb, cv2.COLOR_BGR2RGB)
    except Exception as e:
        st.error(f"Error downloading image from URL: {e}. Please ensure it is a direct image link.")

# Process if we successfully obtained an image
if img_rgb is not None:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Image")
        st.image(img_rgb, use_container_width=True)

    with st.spinner("Analyzing and extracting line art details..."):
        # Step 1: Smooth scaling
        h, w = img_rgb.shape[:2]
        new_w, new_h = int(w * resize_scale), int(h * resize_scale)
        img_large = cv2.resize(img_rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # Step 2: Edge preserving bilateral filtering
        smooth = cv2.bilateralFilter(img_large, bilateral_d, 75, 25)

        # Step 3: Edge Enhancement via Canny
        gray = cv2.cvtColor(smooth, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, threshold1=canny_low, threshold2=canny_high)

        # Step 4: Line Thickening
        if dilate_iter > 0:
            kernel = np.ones((2, 2), np.uint8)
            edges = cv2.dilate(edges, kernel, iterations=dilate_iter)

        # Step 5: Finding contour nodes
        contours, hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        original_nodes = 0
        for cnt in contours:
            epsilon = 0.002 * cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, epsilon, True)
            original_nodes += len(approx)

    with col2:
        st.subheader("Extracted Line Art")
        # Display the edge detected binary image
        st.image(edges, use_container_width=True, clamp=True)

    # Output detailed metrics in columns
    st.write("---")
    st.subheader("📈 Line Art Diagnostics")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Detected Shape Contours</div>
            <div class="metric-value">{len(contours)}</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Total Raster-Space Line Nodes</div>
            <div class="metric-value">{original_nodes}</div>
        </div>
        """, unsafe_allow_html=True)

    # ----------------- VECTORIZATION PROCESS -----------------
    st.write("---")
    st.subheader("⚡ Vectorizing to Scalable Vector Graphics (SVG)")

    if st.button("Generate & Optimize Vector SVG", type="primary"):
        with st.spinner("Converting processed PNG lines to high-fidelity SVG paths..."):
            
            # Save intermediate processed image
            processed_path = "temp_processed.png"
            cv2.imwrite(processed_path, edges)

            # Generate Unique output file name
            timestamp = int(time.time())
            svg_output = f"huggingface_vector_{timestamp}.svg"

            # Execute binary-mode color tracing using VTracer
            convert_image_to_svg_py(
                processed_path,
                svg_output,
                colormode='binary',
                filter_speckle=speckle_filter,
                color_precision=color_precision,
                layer_difference=12,
                mode='spline',
                corner_threshold=corner_threshold,
                length_threshold=length_threshold,
                splice_threshold=splice_threshold
            )

            if os.path.exists(svg_output):
                # Analyze output vector SVG
                paths, attributes = svg2paths(svg_output)
                path_count = len(paths)

                # Store metadata for node editing
                st.session_state.svg_width = int(edges.shape[1])
                st.session_state.svg_height = int(edges.shape[0])

                svg_nodes = set()
                for path in paths:
                    for segment in path:
                        # Track unique anchor node counts
                        svg_nodes.add((round(segment.start.real, 2), round(segment.start.imag, 2)))
                        svg_nodes.add((round(segment.end.real, 2), round(segment.end.imag, 2)))
                
                svg_node_count = len(svg_nodes)

                # Read SVG string data for Streamlit download button
                with open(svg_output, "rb") as file:
                    svg_bytes = file.read()

                # Set state variables to keep components loaded on screen across interactions
                st.session_state.svg_generated = True
                st.session_state.svg_bytes = svg_bytes
                st.session_state.path_count = path_count
                st.session_state.svg_node_count = svg_node_count
                st.session_state.svg_filename = svg_output

                # Clean up residual files
                if os.path.exists(processed_path):
                    os.remove(processed_path)
                if os.path.exists(svg_output):
                    os.remove(svg_output)
            else:
                st.error("Vectorization process failed! Try adjusting parameter ranges on the sidebar.")

    # ----------------- DISPLAY OF ORIGINAL VECTOR OUTPUT -----------------
    if st.session_state.svg_generated:
        # Show conversion metrics
        sc_col1, sc_col2 = st.columns(2)
        with sc_col1:
            st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid #2ecc71;">
                <div class="metric-title">Generated Vector Paths</div>
                <div class="metric-value">{st.session_state.path_count}</div>
            </div>
            """, unsafe_allow_html=True)
        with sc_col2:
            st.markdown(f"""
            <div class="metric-card" style="border-left: 5px solid #2ecc71;">
                <div class="metric-title">Converted True Vector Nodes</div>
                <div class="metric-value">{st.session_state.svg_node_count}</div>
            </div>
            """, unsafe_allow_html=True)

        st.subheader("👀 Real-time Vector Graphics Preview (Fully Scalable)")
        
        try:
            # Decode binary contents and render using the iframe template precisely as you had it
            svg_content = st.session_state.svg_bytes.decode('utf-8')
            b64_svg = base64.b64encode(svg_content.encode('utf-8')).decode('utf-8')
            svg_html = f'<div style="display: flex; justify-content: center;"><img src="data:image/svg+xml;base64,{b64_svg}" style="max-width: 100%; height: auto; max-height: 500px;"/></div>'
            st.components.v1.html(svg_html, height=520, scrolling=True)
        except Exception as e:
            st.error(f"Could not render vector preview: {e}")

        # Streamlit Direct File Downloader
        st.download_button(
            label="📥 Download SVG Vector File",
            data=st.session_state.svg_bytes,
            file_name=st.session_state.svg_filename,
            mime="image/svg+xml",
            help="Click to download the pristine vectorized SVG file."
        )

       
        # ----------------- DRAGGABLE VECTOR NODE EDITOR SECTION -----------------
        st.write("---")
        with st.expander("🛠️ Open Professional Paper.js Vector Editor", expanded=False):
            st.subheader("✏️ Vector Node Adjustments")
            st.markdown("Click and drag blue nodes to adjust vector paths in real-time.")

            # Prepare the editor HTML by injecting the SVG content
            # We use the same variable 'svg_content' generated earlier
            vector_editor_html = """

 <!DOCTYPE html>
<html>
<head>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/paper.js/0.12.17/paper-full.min.js"></script>
    <style>
        body { margin: 0; background: #12151c; overflow: hidden; }
        #canvas { width: 100vw; height: 100vh; display: block; cursor: crosshair; }
        .controls { position: absolute; top: 10px; left: 10px; z-index: 10; display: flex; gap: 10px; }
        button { padding: 8px 16px; cursor: pointer; border-radius: 5px; border: none; font-weight: bold; }
    </style>
</head>
<body>
    <div class="controls">
        <button onclick="exportSVG()" style="background:#2ecc71; color:white;">Export Edited SVG</button>
    </div>
    <canvas id="canvas" resize></canvas>

    <script type="text/javascript">

paper.setup('canvas');

const tool = new paper.Tool();
let selectedSegment = null;
let importedItem = null;

const svgData = `{{escaped_svg_content}}`;

const parser = new DOMParser();
const doc = parser.parseFromString(svgData, "image/svg+xml");
const svgElement = doc.documentElement;

// Remove problematic sizing from SVG
svgElement.removeAttribute("width");
svgElement.removeAttribute("height");

paper.project.importSVG(svgElement, function(item) {

    if (!item) {
        console.error("SVG import failed");
        return;
    }

    importedItem = item;

    // -----------------------------
    // FIT SVG TO VIEW
    // -----------------------------

    const targetBounds =
        paper.view.bounds.clone().scale(0.9);

    importedItem.fitBounds(targetBounds);

    importedItem.position = paper.view.center;

    // -----------------------------
    // STYLE ALL PATHS
    // -----------------------------

    function styleItems(obj) {

        if (obj instanceof paper.Path) {

            obj.strokeColor = '#3498db';

            if (!obj.strokeWidth || obj.strokeWidth === 0)
                obj.strokeWidth = 2;

            obj.selectedColor = '#f1c40f';

            // show nodes
            obj.fullySelected = true;
        }

        if (obj.children) {
            obj.children.forEach(child => {
                styleItems(child);
            });
        }
    }

    styleItems(importedItem);

    paper.view.update();

    console.log(
        "SVG Bounds:",
        importedItem.bounds
    );
});


// -----------------------------------
// NODE SELECTION
// -----------------------------------

tool.onMouseDown = function(event) {

    selectedSegment = null;

    const hitResult = paper.project.hitTest(
        event.point,
        {
            segments: true,
            tolerance: 15
        }
    );

    if (hitResult && hitResult.segment) {

        selectedSegment = hitResult.segment;

        selectedSegment.selected = true;
    }
};


// -----------------------------------
// NODE DRAGGING
// -----------------------------------

tool.onMouseDrag = function(event) {

    if (!selectedSegment) return;

    selectedSegment.point =
        selectedSegment.point.add(event.delta);

    paper.view.update();
};


// -----------------------------------
// DESELECT
// -----------------------------------

tool.onMouseUp = function() {

    if (selectedSegment) {
        selectedSegment.selected = false;
    }

    selectedSegment = null;
};


// -----------------------------------
// EXPORT SVG
// -----------------------------------

function exportSVG() {

    const svgString =
        paper.project.exportSVG({
            asString: true,
            precision: 3
        });

    const blob = new Blob(
        [svgString],
        { type: "image/svg+xml" }
    );

    const link = document.createElement("a");

    link.href =
        URL.createObjectURL(blob);

    link.download =
        "edited_professional.svg";

    document.body.appendChild(link);

    link.click();

    document.body.removeChild(link);
}


// -----------------------------------
// RESPONSIVE RESIZE
// -----------------------------------

window.addEventListener("resize", () => {

    paper.view.viewSize =
        new paper.Size(
            window.innerWidth,
            window.innerHeight
        );

    if (importedItem) {

        importedItem.fitBounds(
            paper.view.bounds.clone().scale(0.9)
        );

        importedItem.position =
            paper.view.center;
    }

    paper.view.update();
});

    </script>
</body>
</html>
       
            """.replace("{{escaped_svg_content}}", svg_content.replace("\\", "\\\\").replace("`", "\\`"))

            # Render in Streamlit
            st.components.v1.html(vector_editor_html, height=550, scrolling=False)

else:
    st.info("💡 Please upload an image or paste a direct image URL above to start extracting line art and converting it to clean, resolution-independent SVG vector graphics.")