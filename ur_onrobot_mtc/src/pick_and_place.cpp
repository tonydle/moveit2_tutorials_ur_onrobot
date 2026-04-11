#include <memory>
#include <thread>

#include <cmath>

#include <Eigen/Geometry>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <geometry_msgs/msg/vector3_stamped.hpp>
#include <moveit_msgs/msg/collision_object.hpp>
#include <moveit_msgs/msg/move_it_error_codes.hpp>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit/task_constructor/solvers.h>
#include <moveit/task_constructor/stages.h>
#include <moveit/task_constructor/task.h>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>

static const rclcpp::Logger LOGGER = rclcpp::get_logger("ur_onrobot_mtc");
namespace mtc = moveit::task_constructor;

class PickAndPlaceTaskNode
{
public:
  explicit PickAndPlaceTaskNode(const rclcpp::NodeOptions& options)
    : node_(std::make_shared<rclcpp::Node>("ur_onrobot_mtc_pick_and_place", options))
  {
  }

  rclcpp::node_interfaces::NodeBaseInterface::SharedPtr getNodeBaseInterface()
  {
    return node_->get_node_base_interface();
  }

  void setupPlanningScene()
  {
    moveit_msgs::msg::CollisionObject table;
    table.header.frame_id = "world";
    table.id = "table";

    shape_msgs::msg::SolidPrimitive table_primitive;
    table_primitive.type = shape_msgs::msg::SolidPrimitive::BOX;
    table_primitive.dimensions = { 1.0, 1.0, 0.1 };

    geometry_msgs::msg::Pose table_pose;
    table_pose.orientation.w = 1.0;
    table_pose.position.x = 0.0;
    table_pose.position.y = 0.0;
    table_pose.position.z = -0.06;

    table.primitives.push_back(table_primitive);
    table.primitive_poses.push_back(table_pose);
    table.operation = moveit_msgs::msg::CollisionObject::ADD;

    moveit_msgs::msg::CollisionObject object;
    object.id = "object";
    object.header.frame_id = "world";
    object.primitives.resize(1);
    object.primitives[0].type = shape_msgs::msg::SolidPrimitive::CYLINDER;
    object.primitives[0].dimensions = { 0.1, 0.02 };

    geometry_msgs::msg::Pose object_pose;
    object_pose.position.x = 0.3;
    object_pose.position.y = -0.2;
    object_pose.position.z = 0.02;
    object_pose.orientation.x = 0.7071;
    object_pose.orientation.y = 0.0;
    object_pose.orientation.z = 0.0;
    object_pose.orientation.w = 0.7071;

    object.primitive_poses.push_back(object_pose);
    object.operation = moveit_msgs::msg::CollisionObject::ADD;

    moveit::planning_interface::PlanningSceneInterface planning_scene_interface;
    planning_scene_interface.applyCollisionObject(table);
    planning_scene_interface.applyCollisionObject(object);
  }

  void doTask()
  {
    task_ = createTask();

    try
    {
      task_.init();
    }
    catch (mtc::InitStageException& exception)
    {
      RCLCPP_ERROR_STREAM(LOGGER, exception);
      return;
    }

    if (!task_.plan(5))
    {
      RCLCPP_ERROR_STREAM(LOGGER, "Task planning failed");
      return;
    }

    task_.introspection().publishSolution(*task_.solutions().front());
    const auto result = task_.execute(*task_.solutions().front());
    if (result.val != moveit_msgs::msg::MoveItErrorCodes::SUCCESS)
    {
      RCLCPP_ERROR_STREAM(LOGGER, "Task execution failed");
    }
  }

private:
  mtc::Task createTask()
  {
    mtc::Task task;
    task.stages()->setName("pick and place demo");
    task.loadRobotModel(node_);

    constexpr auto kArmGroupName = "ur_onrobot_manipulator";
    constexpr auto kHandGroupName = "ur_onrobot_gripper";
    constexpr auto kHandFrame = "gripper_tcp";

    task.setProperty("group", kArmGroupName);
    task.setProperty("eef", kHandGroupName);
    task.setProperty("ik_frame", kHandFrame);

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
    mtc::Stage* current_state_ptr = nullptr;
#pragma GCC diagnostic pop

    auto current_state = std::make_unique<mtc::stages::CurrentState>("current");
    current_state_ptr = current_state.get();
    task.add(std::move(current_state));

    auto sampling_planner = std::make_shared<mtc::solvers::PipelinePlanner>(node_);
    auto interpolation_planner = std::make_shared<mtc::solvers::JointInterpolationPlanner>();

    auto cartesian_planner = std::make_shared<mtc::solvers::CartesianPath>();
    cartesian_planner->setMaxVelocityScalingFactor(1.0);
    cartesian_planner->setMaxAccelerationScalingFactor(1.0);
    cartesian_planner->setStepSize(0.01);

    auto open_hand = std::make_unique<mtc::stages::MoveTo>("open hand", interpolation_planner);
    open_hand->setGroup(kHandGroupName);
    open_hand->setGoal("open");
    task.add(std::move(open_hand));

    auto move_to_pick = std::make_unique<mtc::stages::Connect>(
        "move to pick",
        mtc::stages::Connect::GroupPlannerVector{{kArmGroupName, sampling_planner}});
    move_to_pick->setTimeout(5.0);
    move_to_pick->properties().configureInitFrom(mtc::Stage::PARENT);
    task.add(std::move(move_to_pick));

    mtc::Stage* attach_object_stage = nullptr;

    {
      auto grasp = std::make_unique<mtc::SerialContainer>("pick object");
      task.properties().exposeTo(grasp->properties(), {"eef", "group", "ik_frame"});
      grasp->properties().configureInitFrom(
          mtc::Stage::PARENT, {"eef", "group", "ik_frame"});

      {
        auto approach = std::make_unique<mtc::stages::MoveRelative>(
            "approach object", cartesian_planner);
        approach->properties().set("marker_ns", "approach_object");
        approach->properties().set("link", kHandFrame);
        approach->properties().configureInitFrom(mtc::Stage::PARENT, {"group"});
        approach->setMinMaxDistance(0.1, 0.15);

        geometry_msgs::msg::Vector3Stamped direction;
        direction.header.frame_id = kHandFrame;
        direction.vector.z = 1.0;
        approach->setDirection(direction);
        grasp->insert(std::move(approach));
      }

      {
        auto generate_grasp_pose =
            std::make_unique<mtc::stages::GenerateGraspPose>("generate grasp pose");
        generate_grasp_pose->properties().configureInitFrom(mtc::Stage::PARENT);
        generate_grasp_pose->properties().set("marker_ns", "grasp_pose");
        generate_grasp_pose->setPreGraspPose("open");
        generate_grasp_pose->setObject("object");
        generate_grasp_pose->setAngleDelta(M_PI / 12);
        generate_grasp_pose->setMonitoredStage(current_state_ptr);

        Eigen::Isometry3d grasp_frame_transform = Eigen::Isometry3d::Identity();
        const Eigen::Quaterniond orientation =
            Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitX()) *
            Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(M_PI / 2, Eigen::Vector3d::UnitZ());
        grasp_frame_transform.linear() = orientation.matrix();

        auto compute_ik = std::make_unique<mtc::stages::ComputeIK>(
            "grasp pose IK", std::move(generate_grasp_pose));
        compute_ik->setMaxIKSolutions(3);
        compute_ik->setMinSolutionDistance(1.0);
        compute_ik->setIKFrame(grasp_frame_transform, kHandFrame);
        compute_ik->properties().configureInitFrom(mtc::Stage::PARENT, {"eef", "group"});
        compute_ik->properties().configureInitFrom(
            mtc::Stage::INTERFACE, {"target_pose"});
        grasp->insert(std::move(compute_ik));
      }

      {
        auto allow_collision = std::make_unique<mtc::stages::ModifyPlanningScene>(
            "allow collision (hand,object)");
        allow_collision->allowCollisions(
            "object",
            task.getRobotModel()
                ->getJointModelGroup(kHandGroupName)
                ->getLinkModelNamesWithCollisionGeometry(),
            true);
        grasp->insert(std::move(allow_collision));
      }

      {
        auto close_hand =
            std::make_unique<mtc::stages::MoveTo>("close hand", interpolation_planner);
        close_hand->setGroup(kHandGroupName);
        close_hand->setGoal("closed");
        grasp->insert(std::move(close_hand));
      }

      {
        auto attach_object =
            std::make_unique<mtc::stages::ModifyPlanningScene>("attach object");
        attach_object->attachObject("object", kHandFrame);
        attach_object_stage = attach_object.get();
        grasp->insert(std::move(attach_object));
      }

      {
        auto lift_object = std::make_unique<mtc::stages::MoveRelative>(
            "lift object", cartesian_planner);
        lift_object->properties().configureInitFrom(mtc::Stage::PARENT, {"group"});
        lift_object->setMinMaxDistance(0.03, 0.08);
        lift_object->setIKFrame(kHandFrame);
        lift_object->properties().set("marker_ns", "lift_object");

        geometry_msgs::msg::Vector3Stamped direction;
        direction.header.frame_id = "world";
        direction.vector.z = 0.5;
        lift_object->setDirection(direction);
        grasp->insert(std::move(lift_object));
      }

      task.add(std::move(grasp));
    }

    auto move_to_place = std::make_unique<mtc::stages::Connect>(
        "move to place",
        mtc::stages::Connect::GroupPlannerVector{{kArmGroupName, sampling_planner}});
    move_to_place->setTimeout(5.0);
    move_to_place->properties().configureInitFrom(mtc::Stage::PARENT);
    task.add(std::move(move_to_place));

    {
      auto place = std::make_unique<mtc::SerialContainer>("place object");
      task.properties().exposeTo(place->properties(), {"eef", "group", "ik_frame"});
      place->properties().configureInitFrom(
          mtc::Stage::PARENT, {"eef", "group", "ik_frame"});

      {
        auto generate_place_pose =
            std::make_unique<mtc::stages::GeneratePlacePose>("generate place pose");
        generate_place_pose->properties().configureInitFrom(mtc::Stage::PARENT);
        generate_place_pose->properties().set("marker_ns", "place_pose");
        generate_place_pose->setObject("object");

        geometry_msgs::msg::PoseStamped target_pose;
        target_pose.header.frame_id = "object";
        target_pose.pose.position.z = -0.4;
        target_pose.pose.orientation.w = 1.0;
        generate_place_pose->setPose(target_pose);
        generate_place_pose->setMonitoredStage(attach_object_stage);

        auto compute_ik = std::make_unique<mtc::stages::ComputeIK>(
            "place pose IK", std::move(generate_place_pose));
        compute_ik->setMaxIKSolutions(2);
        compute_ik->setMinSolutionDistance(1.0);
        compute_ik->setIKFrame("object");
        compute_ik->properties().configureInitFrom(mtc::Stage::PARENT, {"eef", "group"});
        compute_ik->properties().configureInitFrom(
            mtc::Stage::INTERFACE, {"target_pose"});
        place->insert(std::move(compute_ik));
      }

      {
        auto open_hand =
            std::make_unique<mtc::stages::MoveTo>("open hand", interpolation_planner);
        open_hand->setGroup(kHandGroupName);
        open_hand->setGoal("open");
        place->insert(std::move(open_hand));
      }

      {
        auto detach_object =
            std::make_unique<mtc::stages::ModifyPlanningScene>("detach object");
        detach_object->detachObject("object", kHandFrame);
        place->insert(std::move(detach_object));
      }

      {
        auto retreat =
            std::make_unique<mtc::stages::MoveRelative>("retreat", cartesian_planner);
        retreat->properties().configureInitFrom(mtc::Stage::PARENT, {"group"});
        retreat->setMinMaxDistance(0.1, 0.3);
        retreat->setIKFrame(kHandFrame);
        retreat->properties().set("marker_ns", "retreat");

        geometry_msgs::msg::Vector3Stamped direction;
        direction.header.frame_id = "world";
        direction.vector.z = 0.5;
        retreat->setDirection(direction);
        place->insert(std::move(retreat));
      }

      {
        auto forbid_collision = std::make_unique<mtc::stages::ModifyPlanningScene>(
            "forbid collision (hand,object)");
        forbid_collision->allowCollisions(
            "object",
            task.getRobotModel()
                ->getJointModelGroup(kHandGroupName)
                ->getLinkModelNamesWithCollisionGeometry(),
            false);
        place->insert(std::move(forbid_collision));
      }

      task.add(std::move(place));
    }

    auto return_home =
        std::make_unique<mtc::stages::MoveTo>("return home", interpolation_planner);
    return_home->properties().configureInitFrom(mtc::Stage::PARENT, {"group"});
    return_home->setGoal("test_configuration");
    task.add(std::move(return_home));

    return task;
  }

  mtc::Task task_;
  rclcpp::Node::SharedPtr node_;
};

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  rclcpp::NodeOptions options;
  options.automatically_declare_parameters_from_overrides(true);

  auto task_node = std::make_shared<PickAndPlaceTaskNode>(options);
  rclcpp::executors::MultiThreadedExecutor executor;

  auto spin_thread = std::make_unique<std::thread>([&executor, &task_node]() {
    executor.add_node(task_node->getNodeBaseInterface());
    executor.spin();
    executor.remove_node(task_node->getNodeBaseInterface());
  });

  task_node->setupPlanningScene();
  task_node->doTask();

  rclcpp::shutdown();
  spin_thread->join();
  return 0;
}
